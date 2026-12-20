"""STAGE 3b: Probabilistic and conformal surrogate models + evaluation metrics."""
from __future__ import annotations

import warnings
from typing import Any

import gpytorch
import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from scipy.stats import norm, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


def get_torch_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_metrics(
    y_true: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    z_95: float = 1.959963984540054,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_mean = np.asarray(y_mean, dtype=float)
    y_std = np.clip(np.asarray(y_std, dtype=float), 1e-6, None)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_mean)))
    mae = float(mean_absolute_error(y_true, y_mean))
    r2 = float(r2_score(y_true, y_mean))
    rho, _ = spearmanr(y_true, y_mean)
    rho = float(rho) if np.isfinite(rho) else 0.0

    nlpd = float(-np.mean(norm.logpdf(y_true, loc=y_mean, scale=y_std)))
    lo = y_mean - z_95 * y_std
    hi = y_mean + z_95 * y_std
    picp = float(np.mean((y_true >= lo) & (y_true <= hi)))
    mpiw = float(np.mean(hi - lo))
    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Spearman_rho": rho,
        "NLPD": nlpd,
        "PICP_95": picp,
        "MPIW_95": mpiw,
    }


def fit_predict_split_conformal(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int = 42,
    alpha: float = 0.05,
    cal_fraction: float = 0.2,
    cfg_sur: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, Any]:
    cfg_sur = cfg_sur or {}

    def make_est(rs: int):
        if model_name == "Ridge":
            alphas = cfg_sur.get("ridge_alphas", [0.01, 0.1, 1.0, 10.0, 100.0])
            return RidgeCV(alphas=alphas)
        if model_name == "RandomForest":
            return RandomForestRegressor(
                n_estimators=int(cfg_sur.get("rf_n_estimators", 300)),
                random_state=rs,
                n_jobs=-1,
            )
        if model_name == "XGBoost":
            return XGBRegressor(
                n_estimators=int(cfg_sur.get("xgb_n_estimators", 300)),
                max_depth=int(cfg_sur.get("xgb_max_depth", 5)),
                learning_rate=float(cfg_sur.get("xgb_learning_rate", 0.05)),
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=rs,
                n_jobs=4,
                verbosity=0,
            )
        raise ValueError(f"Unknown model: {model_name}")

    if len(X_train) >= 30:
        idx_fit, idx_cal = train_test_split(
            np.arange(len(X_train)), test_size=cal_fraction, random_state=seed
        )
        cal_model = make_est(seed)
        cal_model.fit(X_train[idx_fit], y_train[idx_fit])
        resid = np.abs(y_train[idx_cal] - cal_model.predict(X_train[idx_cal]))
        n_cal = len(idx_cal)
        q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
        q_hat = float(np.quantile(resid, q_level))
    else:
        q_hat = float(np.std(y_train)) * 1.96

    # Predict test set with the SAME proper-train model that calibrated q_hat
    # so finite-sample split-conformal exchangeability holds strictly.
    if len(X_train) >= 30:
        y_pred = cal_model.predict(X_test)
        out_model = cal_model
    else:
        out_model = make_est(seed)
        out_model.fit(X_train, y_train)
        y_pred = out_model.predict(X_test)
    # Gaussian-equivalent std for unified NLPD comparison (approximation for constant-width conformal)
    sigma_eq = np.full_like(y_pred, max(q_hat / 1.959963984540054, 1e-4), dtype=float)
    return y_pred, sigma_eq, out_model


def fit_single_task_gp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    max_train: int | None = None,
    n_restarts: int = 2,
    device: torch.device | None = None,
) -> tuple[SingleTaskGP, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or get_torch_device()
    dtype = torch.double

    if max_train is not None and len(X_train) > max_train:
        rng = np.random.default_rng(seed)
        sub_idx = rng.choice(len(X_train), size=max_train, replace=False)
        X_use = X_train[sub_idx]
        y_use = y_train[sub_idx]
    else:
        X_use = X_train
        y_use = y_train

    y_mu = float(np.mean(y_use))
    y_sd = float(np.std(y_use))
    if y_sd < 1e-8:
        y_sd = 1.0
    y_std_arr = (y_use - y_mu) / y_sd

    tx = torch.tensor(X_use, dtype=dtype, device=device)
    ty = torch.tensor(y_std_arr, dtype=dtype, device=device).unsqueeze(-1)
    x_min = tx.min(dim=0).values
    x_max = tx.max(dim=0).values
    x_rng = torch.clamp(x_max - x_min, min=1e-6)
    tx_n = (tx - x_min) / x_rng

    covar = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=tx_n.shape[-1]))
    model = SingleTaskGP(train_X=tx_n, train_Y=ty, covar_module=covar)
    model.likelihood.noise = torch.tensor(0.05, dtype=dtype, device=device)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)

    best_mll = -np.inf
    best_state = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for r in range(max(1, n_restarts)):
            try:
                if r > 0:
                    torch.manual_seed(seed + 100 * r)
                    with torch.no_grad():
                        ls_init = torch.exp(torch.empty_like(model.covar_module.base_kernel.lengthscale).uniform_(-1.2, 1.2))
                        model.covar_module.base_kernel.lengthscale = ls_init
                        model.likelihood.noise = torch.tensor(0.03 + 0.07 * r, dtype=dtype, device=device)
                fit_gpytorch_mll(mll, optimizer_kwargs={"options": {"maxiter": 120}})
                model.eval()
                with torch.no_grad():
                    val = float(mll(model(tx_n), ty.squeeze(-1)).item())
                if np.isfinite(val) and val > best_mll:
                    best_mll = val
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            except Exception:
                continue

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    meta = {
        "y_mu": y_mu,
        "y_sd": y_sd,
        "x_min": x_min.detach().cpu().numpy(),
        "x_rng": x_rng.detach().cpu().numpy(),
        "n_gp_train": int(len(X_use)),
        "mll": float(best_mll),
    }
    return model, meta


def predict_gp(model: SingleTaskGP, meta: dict[str, Any], X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    x_min = torch.tensor(meta["x_min"], dtype=dtype, device=device)
    x_rng = torch.tensor(meta["x_rng"], dtype=dtype, device=device)
    tx = (torch.tensor(X_test, dtype=dtype, device=device) - x_min) / x_rng
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        post = model.posterior(tx, observation_noise=True)
        mu = post.mean.squeeze(-1).cpu().numpy() * meta["y_sd"] + meta["y_mu"]
        var = torch.clamp(post.variance.squeeze(-1), min=1e-10).cpu().numpy()
        sd = np.sqrt(var) * meta["y_sd"]
    return mu, sd
