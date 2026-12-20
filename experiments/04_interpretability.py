"""STAGE 5: SHAP importance, P x v interactions, GP ARD comparison, and Fe-alloy windows."""
from __future__ import annotations

import os
import random
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import yaml
from scipy.stats import spearmanr

from src.interpretability import (
    compute_shap_values,
    extract_ard_relevance,
    load_tierC_models,
    summarize_fe_feasible_windows,
)
from src.plotting import PALETTE, save_figure, set_publication_style


def plot_fig12_shap_global(shap_vals: np.ndarray, X_raw_df: pd.DataFrame, feat_names: list[str], out_dir: Path) -> None:
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    order = np.argsort(mean_abs)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.3]})
    axes[0].barh([feat_names[i] for i in order], mean_abs[order], color="#0072B2", edgecolor="black", linewidth=0.4)
    axes[0].set_xlabel(r"Mean $|$SHAP$|$ (% Relative Density)")
    axes[0].set_title(f"(a) Global Feature Importance (XGBoost, $n={len(X_raw_df)}$)")

    # Beeswarm on raw feature values for interpretable color scale
    plt.sca(axes[1])
    shap.summary_plot(
        shap_vals,
        features=X_raw_df[feat_names].to_numpy(),
        feature_names=feat_names,
        show=False,
        plot_size=None,
        color_bar_label="Feature value (low to high)",
    )
    axes[1].set_title("(b) SHAP Value Distribution (Beeswarm)")
    axes[1].set_xlabel("SHAP impact on predicted RD (%)")
    fig.tight_layout()
    save_figure(fig, out_dir / "fig12_shap_global_importance")


def plot_fig13_interaction(shap_vals: np.ndarray, df_dens: pd.DataFrame, feat_names: list[str], out_dir: Path) -> None:
    idx_p = feat_names.index("P_W")
    idx_v = feat_names.index("v_mm_s")
    idx_h = feat_names.index("h_mm")
    idx_l = feat_names.index("l_mm")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
    sc1 = axes[0].scatter(
        df_dens["P_W"], shap_vals[:, idx_p], c=np.log10(df_dens["v_mm_s"]),
        cmap="viridis", s=16, alpha=0.8,
    )
    axes[0].axhline(0, color="black", linestyle="--", linewidth=0.7)
    axes[0].set_xlabel("Laser Power, $P$ (W)")
    axes[0].set_ylabel("SHAP Value for $P$ (% RD)")
    axes[0].set_title(r"(a) $P \times v$ Interaction Effect on RD")
    fig.colorbar(sc1, ax=axes[0], label=r"$\log_{10}(v / \mathrm{mm\,s^{-1}})$")

    sc2 = axes[1].scatter(
        df_dens["v_mm_s"], shap_vals[:, idx_v], c=df_dens["P_W"],
        cmap="plasma", s=16, alpha=0.8,
    )
    axes[1].set_xscale("log")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=0.7)
    axes[1].set_xlabel("Scan Speed, $v$ (mm/s)")
    axes[1].set_ylabel("SHAP Value for $v$ (% RD)")
    axes[1].set_title(r"(b) $v \times P$ Interaction Effect on RD")
    fig.colorbar(sc2, ax=axes[1], label="Laser Power, $P$ (W)")

    fig.tight_layout()
    save_figure(fig, out_dir / "fig13_shap_power_speed_interaction")


def plot_fig14_shap_vs_ard(comp_df: pd.DataFrame, out_dir: Path) -> None:
    df_s = comp_df.sort_values("shap_norm_importance", ascending=True).reset_index(drop=True)
    y = np.arange(len(df_s))
    h = 0.37

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    axes[0].barh(y - h / 2, df_s["shap_norm_importance"], height=h, color="#0072B2", label="XGBoost SHAP (norm.)")
    axes[0].barh(y + h / 2, df_s["gp_ard_norm_importance"], height=h, color="#D55E00", label=r"GP ARD $1/\ell$ (norm.)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df_s["feature"])
    axes[0].set_xlabel("Normalized Relevance Share")
    axes[0].set_title("(a) SHAP vs. GP ARD Relevance")
    axes[0].legend(loc="lower right", fontsize=8)

    rho, pval = spearmanr(comp_df["shap_norm_importance"], comp_df["gp_ard_norm_importance"])
    axes[1].scatter(comp_df["shap_norm_importance"], comp_df["gp_ard_norm_importance"],
                    s=70, color="#009E73", edgecolor="black", linewidth=0.6)
    offsets = {
        "P_W": (-32, 12),
        "v_mm_s": (10, 6),
        "h_mm": (-44, 10),
        "l_mm": (14, -8),
        "dS_mix": (22, 34),
        "delta_chi": (28, 16),
        "r_bar": (40, -10),
        "k_rom_W_mK": (66, 4),
        "delta_r": (68, 22),
        "VEC": (76, 42),
        "T_m_rom": (80, 62),
        "chi_bar": (82, 82),
        "M_bar": (84, 102),
    }
    for _, r in comp_df.iterrows():
        dx, dy = offsets.get(r["feature"], (6, 4))
        axes[1].annotate(
            r["feature"],
            (r["shap_norm_importance"], r["gp_ard_norm_importance"]),
            textcoords="offset points", xytext=(dx, dy), fontsize=7.2,
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6, shrinkA=0, shrinkB=2),
        )
    lim = max(comp_df["shap_norm_importance"].max(), comp_df["gp_ard_norm_importance"].max()) * 1.15
    axes[1].plot([0, lim], [0, lim], "k--", linewidth=0.8)
    axes[1].set_xlim(-0.02, lim * 1.02)
    axes[1].set_ylim(-0.02, lim * 1.02)
    axes[1].set_xlabel("Normalized SHAP Importance")
    axes[1].set_ylabel(r"Normalized GP ARD Relevance ($1/\ell$)")
    axes[1].set_title(rf"(b) Rank Agreement ($\rho_s = {rho:.3f}$, $p = {pval:.3g}$)")
    fig.tight_layout()
    save_figure(fig, out_dir / "fig14_shap_vs_gp_ard")


def plot_fig15_fe_windows(df_dens: pd.DataFrame, rd_threshold: float, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))
    for ax, alloy in zip(axes, ["316L", "18Ni300"]):
        g = df_dens[df_dens["alloy"] == alloy]
        feas = g[g["RD_pct"] >= rd_threshold]
        infeas = g[g["RD_pct"] < rd_threshold]
        ax.scatter(infeas["v_mm_s"], infeas["P_W"], s=22, color="#B0B0B0", alpha=0.65,
                   marker="x", label=f"RD < {rd_threshold:.1f}% ($n={len(infeas)}$)")
        ax.scatter(feas["v_mm_s"], feas["P_W"], s=38, color="#009E73", edgecolor="black", linewidth=0.5,
                   alpha=0.88, label=rf"RD $\geq$ {rd_threshold:.1f}% ($n={len(feas)}$)")
        # Overlay iso-VED guide lines assuming median h and l
        h_med = float(g["h_mm"].median())
        l_med = float(g["l_mm"].median())
        vs = np.linspace(max(100, g["v_mm_s"].min()), g["v_mm_s"].max(), 100)
        for ved_val, ls in [(50, ":"), (100, "--")]:
            ax.plot(vs, ved_val * vs * h_med * l_med, color="#333333", linestyle=ls, linewidth=0.8,
                    label=f"VED={ved_val} J/mm$^3$ ($h,l$ med.)")
        ax.set_xlim(0, min(g["v_mm_s"].max() * 1.05, 3000))
        ax.set_ylim(0, g["P_W"].max() * 1.1)
        ax.set_xlabel("Scan Speed, $v$ (mm/s)")
        ax.set_ylabel("Laser Power, $P$ (W)")
        ax.set_title(f"{alloy}: Empirical Feasible Window ($n={len(g)}$)")
        ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, out_dir / "fig15_fe_alloy_feasible_windows")


def main() -> None:
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    seed = int(cfg["project"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    set_publication_style()

    df_dens = pd.read_parquet(cfg["paths"]["density_featurized"])
    df_mech = pd.read_parquet(cfg["paths"]["mechanical_featurized"])
    mod_dir = Path(cfg["paths"]["models_dir"])
    tab_dir = Path(cfg["paths"]["tables_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"])
    rd_thr = float(cfg["optimization"]["rd_threshold_pct"])

    xgb_bundle, gp, _ = load_tierC_models(mod_dir)
    shap_vals, _, feat_names = compute_shap_values(xgb_bundle, df_dens)
    ard_df = extract_ard_relevance(gp, feat_names)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    shap_norm = mean_abs_shap / np.sum(mean_abs_shap)
    comp_df = ard_df.copy()
    comp_df["shap_mean_abs"] = mean_abs_shap
    comp_df["shap_norm_importance"] = shap_norm
    comp_df = comp_df.sort_values("shap_norm_importance", ascending=False).reset_index(drop=True)
    comp_df.to_csv(tab_dir / "table12_shap_vs_gp_ard.csv", index=False)
    (tab_dir / "table12_shap_vs_gp_ard.md").write_text(comp_df.to_markdown(index=False) + "\n")

    t11 = summarize_fe_feasible_windows(df_dens, df_mech, rd_threshold=rd_thr)
    t11.to_csv(tab_dir / "table11_fe_alloy_feasible_windows.csv", index=False)
    (tab_dir / "table11_fe_alloy_feasible_windows.md").write_text(t11.to_markdown(index=False) + "\n")

    plot_fig12_shap_global(shap_vals, df_dens, feat_names, fig_dir)
    plot_fig13_interaction(shap_vals, df_dens, feat_names, fig_dir)
    plot_fig14_shap_vs_ard(comp_df, fig_dir)
    plot_fig15_fe_windows(df_dens, rd_thr, fig_dir)

    rho, pval = spearmanr(comp_df["shap_norm_importance"], comp_df["gp_ard_norm_importance"])
    print("Stage 5 completed cleanly.")
    print(f"SHAP vs GP ARD Spearman rho = {rho:.4f} (p = {pval:.4g})")
    print("\n--- SHAP vs GP ARD Top Features ---")
    print(comp_df[["feature", "shap_mean_abs", "shap_norm_importance", "gp_lengthscale", "gp_ard_norm_importance"]].to_string(index=False))
    print("\n--- Table 11: Fe-Alloy Feasible Windows ---")
    print(t11[["dataset", "alloy", "regime", "n", "pct_of_alloy", "P_W_median", "v_mm_s_median", "h_mm_median", "l_mm_median", "VED_J_mm3_median", "build_rate_mm3_s_median"]].to_string(index=False))


if __name__ == "__main__":
    main()
