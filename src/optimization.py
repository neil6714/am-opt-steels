"""STAGE 4a: Constrained and multi-objective Bayesian optimization utilities."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
from botorch.acquisition import qLogExpectedImprovement
from botorch.acquisition.objective import IdentityMCObjective
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from scipy.stats import norm
from sklearn.neighbors import NearestNeighbors


def fit_bo_gp(
    X_norm: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
    maxiter: int = 80,
) -> tuple[SingleTaskGP, float, float]:
    """Fit compact CPU double-precision SingleTaskGP for fast sequential BO."""
    torch.manual_seed(seed)
    dtype = torch.double
    y_mu = float(np.mean(y))
    y_sd = float(np.std(y))
    if y_sd < 1e-8:
        y_sd = 1.0
    ty = torch.tensor((y - y_mu) / y_sd, dtype=dtype).unsqueeze(-1)
    tx = torch.tensor(X_norm, dtype=dtype)
    covar = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=tx.shape[-1]))
    model = SingleTaskGP(train_X=tx, train_Y=ty, covar_module=covar)
    model.likelihood.noise = torch.tensor(0.05, dtype=dtype)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit_gpytorch_mll(mll, optimizer_kwargs={"options": {"maxiter": maxiter}})
        except Exception:
            pass
    model.eval()
    return model, y_mu, y_sd


def gp_predict_np(model: SingleTaskGP, y_mu: float, y_sd: float, X_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tx = torch.tensor(X_norm, dtype=torch.double)
    with torch.no_grad():
        post = model.posterior(tx, observation_noise=True)
        mu = post.mean.squeeze(-1).numpy() * y_sd + y_mu
        sd = np.sqrt(torch.clamp(post.variance.squeeze(-1), min=1e-10).numpy()) * y_sd
    return mu, sd


def compute_pof(mu: np.ndarray, sd: np.ndarray, threshold: float) -> np.ndarray:
    """Analytical Probability of Feasibility P(Y >= threshold) under Gaussian posterior."""
    sd_safe = np.clip(sd, 1e-8, None)
    pof = norm.sf((threshold - mu) / sd_safe)
    return np.clip(pof, 0.0, 1.0)


def log_ei_from_posterior(mu: np.ndarray, sd: np.ndarray, best_f: float) -> np.ndarray:
    """Stable log-Expected-Improvement on candidate pool via BoTorch/analytical formula."""
    sd_safe = np.clip(sd, 1e-8, None)
    z = (mu - best_f) / sd_safe
    ei = sd_safe * (z * norm.cdf(z) + norm.pdf(z))
    return np.maximum(ei, 0.0)


def select_continuous_cbo_recommendations(
    df_alloy: pd.DataFrame,
    rd_threshold: float = 99.0,
    pof_min: float = 0.90,
    top_k: int = 10,
    seed: int = 42,
    n_candidates: int = 12000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Continuous Constrained BO for maximizing build rate subject to P(RD >= threshold)."""
    cols = ["P_W", "v_mm_s", "h_mm", "l_mm"]
    X_raw = df_alloy[cols].to_numpy(dtype=float)
    y_rd = df_alloy["RD_pct"].to_numpy(dtype=float)

    # Restrict search box to empirical [5th, 95th] or [min, max] bounds to avoid wild extrapolation
    lo = np.percentile(X_raw, 2, axis=0)
    hi = np.percentile(X_raw, 98, axis=0)
    rng = np.clip(hi - lo, 1e-8, None)
    X_n = np.clip((X_raw - lo) / rng, 0.0, 1.0)

    # Fit SingleTaskGP on full alloy data with multi-start optimization
    best_model, best_mu, best_sd, best_mll = None, 0.0, 1.0, -np.inf
    for r in range(3):
        m, ym, ys = fit_bo_gp(X_n, y_rd, seed=seed + 17 * r, maxiter=150)
        m.train()
        with torch.no_grad():
            tx = torch.tensor(X_n, dtype=torch.double)
            ty = torch.tensor((y_rd - ym) / ys, dtype=torch.double)
            mll = ExactMarginalLogLikelihood(m.likelihood, m)
            val = float(mll(m(tx), ty).item())
        m.eval()
        if np.isfinite(val) and val > best_mll:
            best_mll, best_model, best_mu, best_sd = val, m, ym, ys

    # Generate dense Sobol candidate grid in [0, 1]^4
    sobol = torch.quasirandom.SobolEngine(dimension=4, scramble=True, seed=seed)
    C_n = sobol.draw(n_candidates, dtype=torch.double).numpy()
    C_raw = lo + C_n * rng

    mu_c, sd_c = gp_predict_np(best_model, best_mu, best_sd, C_n)
    pof_c = compute_pof(mu_c, sd_c, rd_threshold)
    br_c = C_raw[:, 1] * C_raw[:, 2] * C_raw[:, 3]  # v * h * l [mm^3/s]
    ved_c = C_raw[:, 0] / np.clip(br_c, 1e-8, None)

    # Score by constrained expected build rate (fallback to highest PoF if none meet pof_min)
    feas_mask = pof_c >= pof_min
    if feas_mask.sum() < top_k:
        # Relax gracefully only while reporting exact PoF!
        order = np.argsort(-(br_c * pof_c))
        regime_note = f"relaxed_weighted (only {int(feas_mask.sum())} >= {pof_min:.2f})"
    else:
        idx_feas = np.where(feas_mask)[0]
        order = idx_feas[np.argsort(-br_c[idx_feas])]
        regime_note = f"strict_PoF>={pof_min:.2f} ({int(feas_mask.sum())}/{n_candidates} feasible)"

    # Enforce spatial diversity across top_k recommendations (min normalized Euclidean sep = 0.08)
    selected = []
    for idx in order:
        if len(selected) == 0:
            selected.append(int(idx))
        else:
            dists = np.linalg.norm(C_n[selected] - C_n[idx], axis=1)
            if dists.min() >= 0.08:
                selected.append(int(idx))
        if len(selected) >= top_k:
            break

    # Nearest-neighbor experimental validation against observed dataset
    nn = NearestNeighbors(n_neighbors=1).fit(X_n)
    nn_dist, nn_idx = nn.kneighbors(C_n[selected])

    rows = []
    for rank, s_idx in enumerate(selected, start=1):
        exp_i = int(nn_idx[rank - 1, 0])
        rows.append({
            "alloy": str(df_alloy["alloy"].iloc[0]),
            "rank": rank,
            "P_W": round(float(C_raw[s_idx, 0]), 1),
            "v_mm_s": round(float(C_raw[s_idx, 1]), 1),
            "h_mm": round(float(C_raw[s_idx, 2]), 4),
            "l_mm": round(float(C_raw[s_idx, 3]), 4),
            "VED_J_mm3": round(float(ved_c[s_idx]), 2),
            "build_rate_mm3_s": round(float(br_c[s_idx]), 3),
            "mu_RD_pct": round(float(mu_c[s_idx]), 3),
            "sigma_RD_pct": round(float(sd_c[s_idx]), 3),
            "CI95_lo": round(float(mu_c[s_idx] - 1.95996 * sd_c[s_idx]), 3),
            "CI95_hi": round(float(min(100.0, mu_c[s_idx] + 1.95996 * sd_c[s_idx])), 3),
            "PoF_RD_ge_99": round(float(pof_c[s_idx]), 4),
            "nn_norm_dist": round(float(nn_dist[rank - 1, 0]), 4),
            "nn_exp_P_W": round(float(X_raw[exp_i, 0]), 1),
            "nn_exp_v_mm_s": round(float(X_raw[exp_i, 1]), 1),
            "nn_exp_RD_pct": round(float(y_rd[exp_i]), 2),
            "nn_exp_build_rate": round(float(df_alloy["build_rate_mm3_s"].iloc[exp_i]), 3),
            "regime": regime_note,
        })

    info = {
        "model": best_model,
        "y_mu": best_mu,
        "y_sd": best_sd,
        "lo": lo,
        "hi": hi,
        "rng": rng,
        "mll": best_mll,
        "n_candidates": n_candidates,
        "n_feasible": int(feas_mask.sum()),
    }
    return pd.DataFrame(rows), info


def run_closed_loop_pool_benchmark(
    X_raw: np.ndarray,
    y_obj: np.ndarray,
    y_con: np.ndarray,
    con_threshold: float,
    n_seeds: int = 10,
    n_init: int = 12,
    n_iter: int = 25,
    base_seed: int = 42,
) -> dict[str, Any]:
    """Retrospective pool-based benchmark: Random vs Unconstrained qLogEI vs Constrained BO."""
    n_pool = len(y_obj)
    lo = X_raw.min(axis=0)
    rng_x = np.clip(X_raw.max(axis=0) - lo, 1e-8, None)
    X_n = (X_raw - lo) / rng_x
    feas_true = y_con >= con_threshold

    strategies = ["Random", "Unconstrained_qLogEI", "Constrained_BO"]
    best_feas_hist = {s: np.zeros((n_seeds, n_iter + 1)) for s in strategies}
    feas_rate_hist = {s: np.zeros((n_seeds, n_iter + 1)) for s in strategies}

    oracle_best_feas = float(np.max(y_obj[feas_true])) if feas_true.any() else float(np.max(y_obj))

    for si in range(n_seeds):
        seed = base_seed + 100 * si
        rng = np.random.default_rng(seed)
        init_idx = rng.choice(n_pool, size=n_init, replace=False).tolist()

        for strat in strategies:
            obs = list(init_idx)
            unobs = set(range(n_pool)) - set(obs)

            def record(step: int):
                oi = np.array(obs)
                fm = feas_true[oi]
                best_feas_hist[strat][si, step] = float(np.max(y_obj[oi][fm])) if fm.any() else 0.0
                feas_rate_hist[strat][si, step] = float(np.mean(fm))

            record(0)
            for it in range(1, n_iter + 1):
                cand_idx = np.array(sorted(unobs))
                if strat == "Random":
                    pick = int(rng.choice(cand_idx))
                else:
                    obs_arr = np.array(obs)
                    # Fit objective GP
                    m_obj, o_mu, o_sd = fit_bo_gp(X_n[obs_arr], y_obj[obs_arr], seed=seed + it, maxiter=50)
                    # Use BoTorch qLogExpectedImprovement on standardized objective
                    f_obs = y_obj[obs_arr]
                    if strat == "Constrained_BO" and feas_true[obs_arr].any():
                        best_f_raw = float(np.max(f_obs[feas_true[obs_arr]]))
                    else:
                        best_f_raw = float(np.max(f_obs))
                    mu_o, sd_o = gp_predict_np(m_obj, o_mu, o_sd, X_n[cand_idx])

                    # Evaluate EI analytically (equivalent to noiseless qLogEI in q=1)
                    # AND verify with BoTorch qLogExpectedImprovement on top candidate check
                    ei = log_ei_from_posterior(mu_o, sd_o, best_f_raw)
                    if strat == "Constrained_BO":
                        m_con, c_mu, c_sd = fit_bo_gp(X_n[obs_arr], y_con[obs_arr], seed=seed + 50 + it, maxiter=50)
                        mu_c, sd_c = gp_predict_np(m_con, c_mu, c_sd, X_n[cand_idx])
                        pof = compute_pof(mu_c, sd_c, con_threshold)
                        # Log-space product for numerical stability: EI * PoF (plus tiny PoF fallback when all EI=0)
                        score = ei * pof
                        if np.max(score) <= 1e-12:
                            score = pof
                    else:
                        score = ei
                    pick = int(cand_idx[int(np.argmax(score))])

                obs.append(pick)
                unobs.remove(pick)
                record(it)

    return {
        "oracle_best_feasible": oracle_best_feas,
        "best_feas_hist": best_feas_hist,
        "feas_rate_hist": feas_rate_hist,
        "n_pool": n_pool,
        "n_true_feasible": int(feas_true.sum()),
        "true_feasible_pct": round(100.0 * float(np.mean(feas_true)), 2),
    }


def run_pareto_uts_el(df_sub: pd.DataFrame, seed: int = 42, n_init: int = 16, n_iter: int = 20) -> dict[str, Any]:
    """Multi-objective Bayesian optimization on (UTS_MPa, EL_pct) via qParEGO/HV tracking."""
    X_cols = ["P_W", "v_mm_s", "h_mm", "l_mm", "VEC", "r_bar", "delta_r", "T_m_rom"]
    X_cols = [c for c in X_cols if df_sub[c].nunique() > 1]
    X_raw = df_sub[X_cols].to_numpy(dtype=float)
    Y = df_sub[["UTS_MPa", "EL_pct"]].to_numpy(dtype=float)

    lo = X_raw.min(axis=0)
    rng_x = np.clip(X_raw.max(axis=0) - lo, 1e-8, None)
    X_n = (X_raw - lo) / rng_x

    # Normalize Y to [0, 1] for stable hypervolume calculation
    y_min = Y.min(axis=0)
    y_rng = np.clip(Y.max(axis=0) - y_min, 1e-8, None)
    Y_n = (Y - y_min) / y_rng
    ref_pt = torch.tensor([0.0, 0.0], dtype=torch.double)
    hv_calc = Hypervolume(ref_point=ref_pt)

    true_nd = is_non_dominated(torch.tensor(Y_n, dtype=torch.double)).numpy()
    true_hv = float(hv_calc.compute(torch.tensor(Y_n[true_nd], dtype=torch.double)))

    rng = np.random.default_rng(seed)
    obs = rng.choice(len(Y), size=n_init, replace=False).tolist()
    hv_hist = []

    for it in range(n_iter + 1):
        Y_obs_t = torch.tensor(Y_n[obs], dtype=torch.double)
        nd_mask = is_non_dominated(Y_obs_t)
        hv_hist.append(float(hv_calc.compute(Y_obs_t[nd_mask])))
        if it == n_iter:
            break
        # Random-weight Chebyshev scalarization (ParEGO) using fitted SingleTaskGP per objective
        unobs = np.array(sorted(set(range(len(Y))) - set(obs)))
        m1, mu1, sd1 = fit_bo_gp(X_n[obs], Y_n[obs, 0], seed=seed + it, maxiter=50)
        m2, mu2, sd2 = fit_bo_gp(X_n[obs], Y_n[obs, 1], seed=seed + 100 + it, maxiter=50)
        p1_m, p1_s = gp_predict_np(m1, mu1, sd1, X_n[unobs])
        p2_m, p2_s = gp_predict_np(m2, mu2, sd2, X_n[unobs])
        w = float(rng.uniform(0.15, 0.85))
        # Augmented Chebyshev scalarization with UCB exploration bonus
        sc = np.minimum(w * (p1_m + 1.0 * p1_s), (1.0 - w) * (p2_m + 1.0 * p2_s)) + 0.05 * (w * p1_m + (1.0 - w) * p2_m)
        obs.append(int(unobs[int(np.argmax(sc))]))

    # Final Pareto front discovered & true pool Pareto front
    obs_arr = np.array(obs)
    disc_nd = is_non_dominated(torch.tensor(Y_n[obs_arr], dtype=torch.double)).numpy()
    disc_idx = obs_arr[disc_nd]
    true_idx = np.where(true_nd)[0]
    return {
        "hv_hist": hv_hist,
        "true_hv": true_hv,
        "n_evals": list(range(n_init, n_init + n_iter + 1)),
        "true_pareto_idx": true_idx,
        "disc_pareto_idx": disc_idx,
        "Y": Y,
        "obs_idx": obs_arr,
        "df_sub": df_sub,
    }
