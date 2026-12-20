"""STAGE 3: 4-tier feature ablation, multi-model CV benchmark, and UQ analysis."""
from __future__ import annotations

import json
import os
import pickle
import random
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import wilcoxon

from src.plotting import PALETTE, save_figure, set_publication_style
from src.surrogates import (
    compute_metrics,
    fit_predict_split_conformal,
    fit_single_task_gp,
    get_torch_device,
    predict_gp,
)
from src.validation import get_feature_tiers, iter_cv_splits, make_preprocessor


def run_benchmark_for_target(
    df: pd.DataFrame,
    target_col: str,
    dataset_kind: str,
    schemes: list[str],
    tiers: dict[str, dict[str, list[str]]],
    models: list[str],
    seed: int,
    cfg: dict,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[tuple[str, str, str], dict[str, np.ndarray]]]:
    df_sub = df.dropna(subset=[target_col]).reset_index(drop=True)
    y_all = df_sub[target_col].to_numpy(dtype=float)
    cfg_sur = cfg["surrogates"]
    n_splits = int(cfg["validation"]["n_splits_cv"])
    alpha = float(cfg["validation"]["conformal_alpha"])

    rows = []
    oof_store: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}

    for scheme in schemes:
        splits = list(iter_cv_splits(df_sub, scheme=scheme, n_splits=n_splits, seed=seed))
        for tier_name, spec in tiers.items():
            ts = time.time()
            for model_name in models:
                oof_mean = np.full(len(df_sub), np.nan)
                oof_std = np.full(len(df_sub), np.nan)
                fold_metrics = []
                for k, (flabel, tr_idx, te_idx) in enumerate(splits):
                    pre = make_preprocessor(spec["num"], spec["cat"])
                    X_tr = pre.fit_transform(df_sub.iloc[tr_idx])
                    X_te = pre.transform(df_sub.iloc[te_idx])
                    y_tr = y_all[tr_idx]
                    y_te = y_all[te_idx]

                    if model_name == "SingleTaskGP":
                        gp, meta = fit_single_task_gp(
                            X_tr, y_tr,
                            seed=seed + k,
                            max_train=int(cfg_sur["gp_max_train_samples"]),
                            n_restarts=int(cfg_sur["gp_training_restarts"]),
                            device=device,
                        )
                        mu, sd = predict_gp(gp, meta, X_te)
                    else:
                        mu, sd, _ = fit_predict_split_conformal(
                            model_name, X_tr, y_tr, X_te,
                            seed=seed + k, alpha=alpha, cfg_sur=cfg_sur,
                        )
                    oof_mean[te_idx] = mu
                    oof_std[te_idx] = sd
                    if len(y_te) >= 3:
                        m = compute_metrics(y_te, mu, sd)
                        m["fold"] = flabel
                        fold_metrics.append(m)

                agg = compute_metrics(y_all, oof_mean, oof_std)
                fold_r2_sd = float(np.std([m["R2"] for m in fold_metrics], ddof=1)) if len(fold_metrics) > 1 else np.nan
                fold_rmse_sd = float(np.std([m["RMSE"] for m in fold_metrics], ddof=1)) if len(fold_metrics) > 1 else np.nan
                rows.append({
                    "dataset": dataset_kind,
                    "target": target_col,
                    "scheme": scheme,
                    "tier": tier_name,
                    "model": model_name,
                    "n": int(len(df_sub)),
                    "RMSE": round(agg["RMSE"], 4),
                    "RMSE_fold_sd": round(fold_rmse_sd, 4) if np.isfinite(fold_rmse_sd) else np.nan,
                    "MAE": round(agg["MAE"], 4),
                    "R2": round(agg["R2"], 4),
                    "R2_fold_sd": round(fold_r2_sd, 4) if np.isfinite(fold_r2_sd) else np.nan,
                    "Spearman_rho": round(agg["Spearman_rho"], 4),
                    "NLPD": round(agg["NLPD"], 4),
                    "PICP_95": round(agg["PICP_95"], 4),
                    "MPIW_95": round(agg["MPIW_95"], 4),
                })
                oof_store[(scheme, tier_name, model_name)] = {
                    "y_true": y_all,
                    "y_mean": oof_mean,
                    "y_std": oof_std,
                    "alloy": df_sub["alloy"].to_numpy(),
                }
            print(f"  [{target_col}] {scheme} / {tier_name} done in {time.time()-ts:.1f}s", flush=True)
    return pd.DataFrame(rows), oof_store


def compute_wilcoxon_tests(
    oof_store: dict[tuple[str, str, str], dict[str, np.ndarray]],
    schemes: list[str],
    models: list[str],
) -> pd.DataFrame:
    comparisons = [
        ("A_VED_only", "B_Process"),
        ("B_Process", "C_Process_Comp"),
        ("C_Process_Comp", "D_Process_Comp_Context"),
    ]
    rows = []
    for scheme in schemes:
        for model in models:
            for t1, t2 in comparisons:
                if (scheme, t1, model) not in oof_store or (scheme, t2, model) not in oof_store:
                    continue
                d1 = oof_store[(scheme, t1, model)]
                d2 = oof_store[(scheme, t2, model)]
                ae1 = np.abs(d1["y_true"] - d1["y_mean"])
                ae2 = np.abs(d2["y_true"] - d2["y_mean"])
                diff = ae1 - ae2
                try:
                    stat, pval = wilcoxon(ae1, ae2, alternative="two-sided")
                except ValueError:
                    stat, pval = np.nan, np.nan
                rows.append({
                    "scheme": scheme,
                    "model": model,
                    "comparison": f"{t1} vs {t2}",
                    "n_pairs": int(len(ae1)),
                    "median_AE_tier1": round(float(np.median(ae1)), 4),
                    "median_AE_tier2": round(float(np.median(ae2)), 4),
                    "median_AE_reduction": round(float(np.median(diff)), 4),
                    "mean_AE_reduction": round(float(np.mean(diff)), 4),
                    "pct_improved": round(float(100.0 * np.mean(diff > 0)), 1),
                    "wilcoxon_stat": float(stat) if np.isfinite(stat) else np.nan,
                    "p_value": float(pval) if np.isfinite(pval) else np.nan,
                })
    return pd.DataFrame(rows)


def plot_fig05_ablation(t4: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    tiers_order = ["A_VED_only", "B_Process", "C_Process_Comp", "D_Process_Comp_Context"]
    tier_labels = ["A: VED\nonly", "B: P,v,h,l", "C: B +\nComp.", "D: C +\nContext"]
    models = ["Ridge", "RandomForest", "XGBoost", "SingleTaskGP"]
    x = np.arange(len(tiers_order))
    w = 0.19

    for i, m in enumerate(models):
        sub = t4[t4["model"] == m].set_index("tier").reindex(tiers_order)
        axes[0].bar(x + (i - 1.5) * w, sub["RMSE"], width=w, color=PALETTE[i], label=m, edgecolor="black", linewidth=0.4)
        axes[1].bar(x + (i - 1.5) * w, sub["R2"], width=w, color=PALETTE[i], label=m, edgecolor="black", linewidth=0.4)

    for ax, ylabel, title in [
        (axes[0], "Out-of-Fold RMSE (% RD)", f"(a) 5-Fold CV RMSE ($n={t4['n'].iloc[0]}$)"),
        (axes[1], r"Out-of-Fold $R^2$", f"(b) 5-Fold CV $R^2$ ($n={t4['n'].iloc[0]}$)"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(tier_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    axes[1].axhline(0, color="black", linewidth=0.6)
    axes[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save_figure(fig, out_dir / "fig05_feature_tier_ablation")


def plot_fig06_parity(oof_store: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.7))
    for ax, model, title in [
        (axes[0], "XGBoost", "(a) XGBoost + Conformal (Tier C)"),
        (axes[1], "SingleTaskGP", "(b) SingleTaskGP Matérn-5/2 ARD (Tier C)"),
    ]:
        d = oof_store[("kfold", "C_Process_Comp", model)]
        yt, ym, ys = d["y_true"], d["y_mean"], d["y_std"]
        alloys = d["alloy"]
        for i, a in enumerate(sorted(np.unique(alloys))):
            mk = alloys == a
            ax.scatter(yt[mk], ym[mk], s=14, alpha=0.72, color=PALETTE[i % len(PALETTE)], label=a)
        lo = min(yt.min(), ym.min()) - 2
        hi = 101
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, label=r"Parity ($y=\hat{y}$)")
        m = compute_metrics(yt, ym, ys)
        txt_box = f"RMSE = {m['RMSE']:.2f}%\n$R^2$ = {m['R2']:.3f}\nPICP$_{{95}}$ = {m['PICP_95']:.3f}"
        ax.text(0.04, 0.78, txt_box, transform=ax.transAxes, fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9))
        ax.set_xlabel("Measured Relative Density (%)")
        ax.set_ylabel("Predicted Relative Density (%)")
        ax.set_title(f"{title} ($n={len(yt)}$)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    axes[0].legend(loc="lower right", fontsize=7, ncol=2)
    fig.tight_layout()
    save_figure(fig, out_dir / "fig06_parity_best_surrogate")


def plot_fig07_uq_calibration(t4: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    sub = t4[t4["tier"].isin(["A_VED_only", "B_Process", "C_Process_Comp"])]
    models = ["Ridge", "RandomForest", "XGBoost", "SingleTaskGP"]
    for i, m in enumerate(models):
        g = sub[sub["model"] == m]
        axes[0].scatter(g["MPIW_95"], g["PICP_95"], s=85, color=PALETTE[i], label=m, edgecolor="black", linewidth=0.5)
        for _, r in g.iterrows():
            axes[0].annotate(r["tier"][0], (r["MPIW_95"], r["PICP_95"]), textcoords="offset points", xytext=(4, 3), fontsize=7)
    axes[0].axhline(0.95, color="#B22222", linestyle="--", linewidth=1.0, label="Nominal 95% coverage")
    axes[0].set_xlabel("Mean 95% Prediction Interval Width, MPIW (%)")
    axes[0].set_ylabel("Empirical 95% Coverage, PICP")
    axes[0].set_title("(a) Sharpness vs. Coverage (Tiers A, B, C)")
    axes[0].legend(loc="lower right", fontsize=7.5)

    t_c = t4[t4["tier"] == "C_Process_Comp"].set_index("model").reindex(models)
    axes[1].bar(models, t_c["NLPD"], color=PALETTE[:len(models)], edgecolor="black", linewidth=0.5)
    axes[1].set_ylabel("Negative Log Predictive Density (NLPD)")
    axes[1].set_title("(b) Tier C Out-of-Fold NLPD (Lower is Better)")
    for xi, v in enumerate(t_c["NLPD"]):
        axes[1].text(xi, v + 0.03, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    save_figure(fig, out_dir / "fig07_uq_calibration_picp_mpiw")


def plot_fig08_loao(oof_store: dict, t5: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    sub = t5[(t5["scheme"].isin(["group_study", "loao"])) & (t5["tier"] == "C_Process_Comp")]
    models = ["Ridge", "RandomForest", "XGBoost", "SingleTaskGP"]
    x = np.arange(len(models))
    w = 0.34
    for j, (sch, lbl) in enumerate([("group_study", "GroupKFold (study)"), ("loao", "Leave-One-Alloy-Out")]):
        g = sub[sub["scheme"] == sch].set_index("model").reindex(models)
        axes[0].bar(x + (j - 0.5) * w, g["RMSE"], width=w, color=PALETTE[j], label=lbl, edgecolor="black", linewidth=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=15)
    axes[0].set_ylabel("Out-of-Fold RMSE (% RD)")
    axes[0].set_title("(a) Extrapolation Across Studies & Alloys (Tier C)")
    axes[0].legend(fontsize=8)

    d_xgb = oof_store[("loao", "C_Process_Comp", "XGBoost")]
    d_gp = oof_store[("loao", "C_Process_Comp", "SingleTaskGP")]
    alloys = sorted(np.unique(d_xgb["alloy"]))
    xa = np.arange(len(alloys))
    xgb_r = [np.sqrt(np.mean((d_xgb["y_true"][d_xgb["alloy"] == a] - d_xgb["y_mean"][d_xgb["alloy"] == a]) ** 2)) for a in alloys]
    gp_r = [np.sqrt(np.mean((d_gp["y_true"][d_gp["alloy"] == a] - d_gp["y_mean"][d_gp["alloy"] == a]) ** 2)) for a in alloys]
    axes[1].bar(xa - w / 2, xgb_r, width=w, color=PALETTE[2], label="XGBoost", edgecolor="black", linewidth=0.5)
    axes[1].bar(xa + w / 2, gp_r, width=w, color=PALETTE[3], label="SingleTaskGP", edgecolor="black", linewidth=0.5)
    axes[1].set_xticks(xa)
    axes[1].set_xticklabels(alloys, rotation=15)
    axes[1].set_ylabel("Held-Out Alloy RMSE (% RD)")
    axes[1].set_title("(b) Per-Alloy LOAO Error (No Alloy One-Hot)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, out_dir / "fig08_loao_generalization")


def main() -> None:
    t0 = time.time()
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    seed = int(cfg["project"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = get_torch_device()
    set_publication_style()
    print(f"Running Stage 3 on device={device}, seed={seed}", flush=True)

    df_dens = pd.read_parquet(cfg["paths"]["density_featurized"])
    df_mech = pd.read_parquet(cfg["paths"]["mechanical_featurized"])
    tab_dir = Path(cfg["paths"]["tables_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"])
    mod_dir = Path(cfg["paths"]["models_dir"])
    for d in (tab_dir, fig_dir, mod_dir):
        d.mkdir(parents=True, exist_ok=True)

    models = ["Ridge", "RandomForest", "XGBoost", "SingleTaskGP"]
    tiers_dens = get_feature_tiers("density")
    schemes = ["kfold", "group_study", "loao"]

    res_dens, oof_dens = run_benchmark_for_target(
        df_dens, "RD_pct", "density", schemes, tiers_dens, models, seed, cfg, device
    )

    t4 = res_dens[res_dens["scheme"] == "kfold"].sort_values(["tier", "RMSE"]).reset_index(drop=True)
    t5 = res_dens[res_dens["scheme"].isin(["group_study", "loao"])].sort_values(["scheme", "tier", "RMSE"]).reset_index(drop=True)
    t6 = compute_wilcoxon_tests(oof_dens, schemes, models)

    t4.to_csv(tab_dir / "table4_surrogate_benchmark_5fold.csv", index=False)
    (tab_dir / "table4_surrogate_benchmark_5fold.md").write_text(t4.to_markdown(index=False) + "\n")
    t5.to_csv(tab_dir / "table5_surrogate_benchmark_group_loao.csv", index=False)
    (tab_dir / "table5_surrogate_benchmark_group_loao.md").write_text(t5.to_markdown(index=False) + "\n")
    t6.to_csv(tab_dir / "table6_wilcoxon_ablation_tests.csv", index=False)
    (tab_dir / "table6_wilcoxon_ablation_tests.md").write_text(t6.to_markdown(index=False) + "\n")

    # Supplementary benchmark on Dovgyy v1.1 mechanical targets
    tm_all = get_feature_tiers("mechanical")
    tiers_mech = {k: tm_all[k] for k in ["A_VED_only", "B_Process", "C_Process_Comp"]}
    mech_dfs = []
    for tgt in ["UTS_MPa", "YS_MPa", "EL_pct"]:
        rdf, _ = run_benchmark_for_target(
            df_mech, tgt, "mechanical", ["kfold", "group_study"], tiers_mech,
            models, seed, cfg, device
        )
        mech_dfs.append(rdf)
    t7 = pd.concat(mech_dfs, ignore_index=True)
    t7.to_csv(tab_dir / "table7_mechanical_surrogate_benchmark.csv", index=False)
    (tab_dir / "table7_mechanical_surrogate_benchmark.md").write_text(t7.to_markdown(index=False) + "\n")

    # Serialize full-data Tier C surrogates (XGBoost & SingleTaskGP) for Stage 5 interpretability
    spec_c = tiers_dens["C_Process_Comp"]
    pre_c = make_preprocessor(spec_c["num"], spec_c["cat"])
    X_all_c = pre_c.fit_transform(df_dens)
    y_all_c = df_dens["RD_pct"].to_numpy(dtype=float)
    _, _, xgb_full = fit_predict_split_conformal("XGBoost", X_all_c, y_all_c, X_all_c[:2], seed=seed, cfg_sur=cfg["surrogates"])
    gp_full, gp_meta = fit_single_task_gp(
        X_all_c, y_all_c, seed=seed,
        max_train=int(cfg["surrogates"]["gp_max_train_samples"]),
        n_restarts=int(cfg["surrogates"]["gp_training_restarts"]),
        device=device,
    )
    with (mod_dir / "density_tierC_xgb.pkl").open("wb") as f:
        pickle.dump({"preprocessor": pre_c, "model": xgb_full, "feature_names": spec_c["num"] + spec_c["cat"]}, f)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in gp_full.state_dict().items()},
        "train_X": gp_full.train_inputs[0].detach().cpu(),
        "train_Y": gp_full.train_targets.detach().cpu(),
        "meta": gp_meta,
        "feature_names": spec_c["num"] + spec_c["cat"],
    }, mod_dir / "density_tierC_gp.pt")
    (mod_dir / "oof_metadata.json").write_text(json.dumps({
        "elapsed_sec": round(time.time() - t0, 1),
        "device": str(device),
        "n_density": int(len(df_dens)),
        "n_mechanical": int(len(df_mech)),
    }, indent=2))

    plot_fig05_ablation(t4, fig_dir)
    plot_fig06_parity(oof_dens, fig_dir)
    plot_fig07_uq_calibration(t4, fig_dir)
    plot_fig08_loao(oof_dens, t5, fig_dir)

    print(f"\nStage 3 completed in {time.time() - t0:.1f}s.", flush=True)
    print("\n--- Table 4: 5-Fold CV Density Benchmark ---")
    print(t4[["tier", "model", "RMSE", "MAE", "R2", "Spearman_rho", "NLPD", "PICP_95", "MPIW_95"]].to_string(index=False))
    print("\n--- Table 5: GroupKFold & LOAO (Tier C) ---")
    print(t5[t5["tier"] == "C_Process_Comp"][["scheme", "model", "RMSE", "R2", "Spearman_rho", "PICP_95", "MPIW_95"]].to_string(index=False))
    print("\n--- Table 6: Wilcoxon Paired Tests (5-Fold CV) ---")
    print(t6[t6["scheme"] == "kfold"][["model", "comparison", "median_AE_tier1", "median_AE_tier2", "pct_improved", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
