"""STAGE 5a: Mechanistic interpretability (TreeExplainer SHAP vs GP ARD lengthscales)."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import torch
from botorch.models import SingleTaskGP
from gpytorch.kernels import MaternKernel, ScaleKernel


def load_tierC_models(models_dir: Path) -> tuple[dict[str, Any], SingleTaskGP, dict[str, Any]]:
    with (models_dir / "density_tierC_xgb.pkl").open("rb") as f:
        xgb_bundle = pickle.load(f)

    gp_ckpt = torch.load(models_dir / "density_tierC_gp.pt", map_location="cpu", weights_only=False)
    tx = gp_ckpt["train_X"].double()
    ty = gp_ckpt["train_Y"].double()
    if ty.ndim == 1:
        ty = ty.unsqueeze(-1)
    covar = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=tx.shape[-1]))
    gp = SingleTaskGP(train_X=tx, train_Y=ty, covar_module=covar)
    gp.load_state_dict(gp_ckpt["state_dict"])
    gp.eval()
    return xgb_bundle, gp, gp_ckpt


def compute_shap_values(xgb_bundle: dict[str, Any], df_dens: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    pre = xgb_bundle["preprocessor"]
    model = xgb_bundle["model"]
    feat_names = xgb_bundle["feature_names"]
    X_t = pre.transform(df_dens)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_t)
    return shap_vals, X_t, feat_names


def extract_ard_relevance(gp: SingleTaskGP, feat_names: list[str]) -> pd.DataFrame:
    ls = gp.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel()
    inv_ls = 1.0 / np.clip(ls, 1e-8, None)
    rel = inv_ls / np.sum(inv_ls)
    return pd.DataFrame({
        "feature": feat_names,
        "gp_lengthscale": ls,
        "gp_inv_lengthscale": inv_ls,
        "gp_ard_norm_importance": rel,
    })


def summarize_fe_feasible_windows(
    df_dens: pd.DataFrame,
    df_mech: pd.DataFrame,
    rd_threshold: float = 99.0,
) -> pd.DataFrame:
    rows = []
    cols = ["P_W", "v_mm_s", "h_mm", "l_mm", "VED_J_mm3", "LED_J_m", "build_rate_mm3_s", "RD_pct"]
    for alloy in ["316L", "18Ni300"]:
        sub = df_dens[df_dens["alloy"] == alloy]
        for lbl, mask in [("Feasible (RD>=99.0%)", sub["RD_pct"] >= rd_threshold), ("Infeasible (RD<99.0%)", sub["RD_pct"] < rd_threshold)]:
            g = sub.loc[mask]
            rec: dict[str, Any] = {
                "dataset": "Barrionuevo2025",
                "alloy": alloy,
                "regime": lbl,
                "n": int(len(g)),
                "pct_of_alloy": round(100.0 * len(g) / max(len(sub), 1), 1),
            }
            for c in cols:
                s = g[c].dropna()
                rec[f"{c}_median"] = round(float(s.median()), 4) if len(s) else np.nan
                rec[f"{c}_p10"] = round(float(s.quantile(0.10)), 4) if len(s) else np.nan
                rec[f"{c}_p90"] = round(float(s.quantile(0.90)), 4) if len(s) else np.nan
            rows.append(rec)

    # Supplement with Dovgyy v1.1 316L empirical density-feasible rows
    sub_m = df_mech[(df_mech["alloy"] == "316L") & df_mech["RD_pct"].notna()]
    for lbl, mask in [("Feasible (RD>=99.0%)", sub_m["RD_pct"] >= rd_threshold), ("Infeasible (RD<99.0%)", sub_m["RD_pct"] < rd_threshold)]:
        g = sub_m.loc[mask]
        rec = {
            "dataset": "Dovgyy2022_v1.1",
            "alloy": "316L",
            "regime": lbl,
            "n": int(len(g)),
            "pct_of_alloy": round(100.0 * len(g) / max(len(sub_m), 1), 1),
        }
        for c in cols:
            s = g[c].dropna()
            rec[f"{c}_median"] = round(float(s.median()), 4) if len(s) else np.nan
            rec[f"{c}_p10"] = round(float(s.quantile(0.10)), 4) if len(s) else np.nan
            rec[f"{c}_p90"] = round(float(s.quantile(0.90)), 4) if len(s) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)
