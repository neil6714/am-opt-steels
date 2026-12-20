"""STAGE 4a: Constrained and multi-objective Bayesian optimization utilities.

All BO acquisition calculations use the latent epistemic GP posterior
(observation_noise=False) so Probability of Feasibility (PoF) and Expected
Improvement target the true latent process mean rather than single-study
aleatoric noise. Relative density targets are modeled in logit space to
enforce the physical (0, 100)% bound.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.neighbors import NearestNeighbors


def rd_to_logit(rd_pct: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Map RD in [0, 100]% to unbounded logit space to enforce physical (0, 100)% bounds."""
    p = np.clip(np.asarray(rd_pct, dtype=float) / 100.0, eps, 1.0 - eps)
    return logit(p)


def logit_to_rd(z: np.ndarray) -> np.ndarray:
    """Inverse logit mapping back to physical relative density (%)."""
    return 100.0 * expit(z)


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


def gp_predict_np(
    model: SingleTaskGP,
    y_mu: float,
    y_sd: float,
    X_norm: np.ndarray,
    observation_noise: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict GP posterior mean and std dev (defaults to latent epistemic variance)."""
    tx = torch.tensor(X_norm, dtype=torch.double)
    with torch.no_grad():
        post = model.posterior(tx, observation_noise=observation_noise)
        mu = post.mean.squeeze(-1).numpy() * y_sd + y_mu
        sd = np.sqrt(torch.clamp(post.variance.squeeze(-1), min=1e-10).numpy()) * y_sd
    return mu, sd


def compute_pof(mu: np.ndarray, sd: np.ndarray, threshold: float) -> np.ndarray:
    """Analytical Probability of Feasibility P(Y >= threshold) under Gaussian posterior."""
    sd_safe = np.clip(sd, 1e-8, None)
    pof = norm.sf((threshold - mu) / sd_safe)
    return np.clip(pof, 0.0, 1.0)


def botorch_log_ei(
    model: SingleTaskGP,
    best_f_std: float,
    X_cand_norm: np.ndarray,
) -> np.ndarray:
    """Evaluate BoTorch analytic LogExpectedImprovement on standardized GP objective."""
    acqf = LogExpectedImprovement(model=model, best_f=best_f_std, maximize=True)
    tx = torch.tensor(X_cand_norm, dtype=torch.double).unsqueeze(1)  # (N, q=1, d)
    with torch.no_grad():
        log_ei = acqf(tx).numpy()
    return log_ei


def select_continuous_cbo_recommendations(
    df_alloy: pd.DataFrame,
    rd_threshold: float = 99.0,
    pof_min: float = 0.90,
    top_k: int = 10,
    seed: int = 42,
    n_candidates: int = 12000,
    trust_region_max_dist: float = 0.25,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Continuous Constrained BO maximizing build rate s.t. latent P(RD >= threshold) >= pof_min.

    Uses a logit-transformed GP target (enforcing RD in (0, 100)%), epistemic latent
    uncertainty (observation_noise=False), and a normalized Euclidean trust region
    around observed experiments (nn_dist <= 0.25) to prevent empty-corner extrapolation.
    """
    cols = ["P_W", "v_mm_s", "h_mm", "l_mm"]
    X_raw = df_alloy[cols].to_numpy(dtype=float)
    y_rd = df_alloy["RD_pct"].to_numpy(dtype=float)

    lo = np.percentile(X_raw, 2, axis=0)
    hi = np.percentile(X_raw, 98, axis=0)
    rng = np.clip(hi - lo, 1e-8, None)
    X_n = np.clip((X_raw - lo) / rng, 0.0, 1.0)

    # Fit SingleTaskGP in logit space so all posterior means & CIs stay strictly in (0, 100)%
    y_logit = rd_to_logit(y_rd)
    thr_logit = float(rd_to_logit(np.array([rd_threshold]))[0])
    best_model, best_mu, best_sd, best_mll = None, 0.0, 1.0, -np.inf
    for r in range(3):
        m, ym, ys = fit_bo_gp(X_n, y_logit, seed=seed + 17 * r, maxiter=150)
        m.train()
        with torch.no_grad():
            tx = torch.tensor(X_n, dtype=torch.double)
            ty = torch.tensor((y_logit - ym) / ys, dtype=torch.double)
            mll = ExactMarginalLogLikelihood(m.likelihood, m)
            val = float(mll(m(tx), ty).item())
        m.eval()
        if np.isfinite(val) and val > best_mll:
            best_mll, best_model, best_mu, best_sd = val, m, ym, ys

    # Generate dense Sobol candidate grid in [0, 1]^4 and restrict to data trust region
    sobol = torch.quasirandom.SobolEngine(dimension=4, scramble=True, seed=seed)
    C_n_all = sobol.draw(n_candidates, dtype=torch.double).numpy()
    nn_all = NearestNeighbors(n_neighbors=1).fit(X_n)
    cand_dists, _ = nn_all.kneighbors(C_n_all)
    in_tr = cand_dists.ravel() <= trust_region_max_dist
    C_n = C_n_all[in_tr] if int(in_tr.sum()) >= top_k else C_n_all
    C_raw = lo + C_n * rng

    # Epistemic latent posterior in logit space -> exact PoF & physical (0, 100)% RD bounds
    mu_z, sd_z = gp_predict_np(best_model, best_mu, best_sd, C_n, observation_noise=False)
    pof_c = compute_pof(mu_z, sd_z, thr_logit)
    mu_c = logit_to_rd(mu_z)
    ci_lo_c = logit_to_rd(mu_z - 1.95996 * sd_z)
    ci_hi_c = logit_to_rd(mu_z + 1.95996 * sd_z)
    sd_c = 0.5 * (ci_hi_c - ci_lo_c) / 1.95996

    br_c = C_raw[:, 1] * C_raw[:, 2] * C_raw[:, 3]
    ved_c = C_raw[:, 0] / np.clip(br_c, 1e-8, None)

    feas_mask = pof_c >= pof_min
    if int(feas_mask.sum()) < top_k:
        order = np.argsort(-(br_c * pof_c))
        regime_note = f"relaxed_weighted ({int(feas_mask.sum())}/{len(C_n)} in TR meet PoF>={pof_min:.2f})"
    else:
        idx_feas = np.where(feas_mask)[0]
        order = idx_feas[np.argsort(-br_c[idx_feas])]
        regime_note = f"strict_PoF>={pof_min:.2f} ({int(feas_mask.sum())}/{len(C_n)} in TR feasible)"

    selected: list[int] = []
    for idx in order:
        if len(selected) == 0:
            selected.append(int(idx))
        else:
            dists = np.linalg.norm(C_n[selected] - C_n[idx], axis=1)
            if dists.min() >= 0.08:
                selected.append(int(idx))
        if len(selected) >= top_k:
            break

    nn_dist, nn_idx = nn_all.kneighbors(C_n[selected])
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
            "CI95_lo": round(float(ci_lo_c[s_idx]), 3),
            "CI95_hi": round(float(ci_hi_c[s_idx]), 3),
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
        "n_candidates": int(len(C_n)),
        "n_candidates_total": n_candidates,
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
    constraint_logit: bool = False,
) -> dict[str, Any]:
    """Retrospective pool benchmark: Random vs Unconstrained LogEI vs Constrained BO.

    Uses BoTorch analytic LogExpectedImprovement and latent epistemic GP variance
    (observation_noise=False). If constraint_logit=True, models the RD constraint
    in logit space.
    """
    n_pool = len(y_obj)
    lo = X_raw.min(axis=0)
    rng_x = np.clip(X_raw.max(axis=0) - lo, 1e-8, None)
    X_n = (X_raw - lo) / rng_x
    feas_true = y_con >= con_threshold

    if constraint_logit:
        y_con_model = rd_to_logit(y_con)
        con_thr_model = float(rd_to_logit(np.array([con_threshold]))[0])
    else:
        y_con_model = y_con
        con_thr_model = con_threshold

    strategies = ["Random", "Unconstrained_LogEI", "Constrained_BO"]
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
                    m_obj, o_mu, o_sd = fit_bo_gp(X_n[obs_arr], y_obj[obs_arr], seed=seed + it, maxiter=50)
                    f_obs = y_obj[obs_arr]
                    if strat == "Constrained_BO" and feas_true[obs_arr].any():
                        best_f_raw = float(np.max(f_obs[feas_true[obs_arr]]))
                    else:
                        best_f_raw = float(np.max(f_obs))
                    best_f_std = (best_f_raw - o_mu) / o_sd
                    log_ei = botorch_log_ei(m_obj, best_f_std, X_n[cand_idx])

                    if strat == "Constrained_BO":
                        m_con, c_mu, c_sd = fit_bo_gp(X_n[obs_arr], y_con_model[obs_arr], seed=seed + 50 + it, maxiter=50)
                        mu_c, sd_c = gp_predict_np(m_con, c_mu, c_sd, X_n[cand_idx], observation_noise=False)
                        pof = compute_pof(mu_c, sd_c, con_thr_model)
                        log_pof = np.log(np.clip(pof, 1e-30, 1.0))
                        score = log_ei + log_pof
                    else:
                        score = log_ei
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
    """Multi-objective BO on (UTS_MPa, EL_pct) via augmented-Chebyshev ParEGO."""
    X_cols = ["P_W", "v_mm_s", "h_mm", "l_mm", "VEC", "r_bar", "delta_r", "T_m_rom"]
    X_cols = [c for c in X_cols if df_sub[c].nunique() > 1]
    X_raw = df_sub[X_cols].to_numpy(dtype=float)
    Y = df_sub[["UTS_MPa", "EL_pct"]].to_numpy(dtype=float)

    lo = X_raw.min(axis=0)
    rng_x = np.clip(X_raw.max(axis=0) - lo, 1e-8, None)
    X_n = (X_raw - lo) / rng_x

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
        unobs = np.array(sorted(set(range(len(Y))) - set(obs)))
        m1, mu1, sd1 = fit_bo_gp(X_n[obs], Y_n[obs, 0], seed=seed + it, maxiter=50)
        m2, mu2, sd2 = fit_bo_gp(X_n[obs], Y_n[obs, 1], seed=seed + 100 + it, maxiter=50)
        p1_m, p1_s = gp_predict_np(m1, mu1, sd1, X_n[unobs], observation_noise=False)
        p2_m, p2_s = gp_predict_np(m2, mu2, sd2, X_n[unobs], observation_noise=False)
        w = float(rng.uniform(0.15, 0.85))
        sc = np.minimum(w * (p1_m + 1.0 * p1_s), (1.0 - w) * (p2_m + 1.0 * p2_s)) + 0.05 * (w * p1_m + (1.0 - w) * p2_m)
        obs.append(int(unobs[int(np.argmax(sc))]))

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
