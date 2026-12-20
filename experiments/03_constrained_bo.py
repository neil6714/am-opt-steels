"""STAGE 4: Constrained BO, closed-loop benchmark, printability maps, and Pareto front."""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.optimization import (
    compute_pof,
    gp_predict_np,
    logit_to_rd,
    rd_to_logit,
    run_closed_loop_pool_benchmark,
    run_pareto_uts_el,
    select_continuous_cbo_recommendations,
)
from src.plotting import PALETTE, save_figure, set_publication_style


def plot_fig09_printability_maps(
    alloy_infos: dict[str, tuple[pd.DataFrame, dict]],
    rd_threshold: float,
    out_dir: Path,
    grid_res: int = 50,
) -> None:
    alloys = list(alloy_infos.keys())
    fig, axes = plt.subplots(len(alloys), 3, figsize=(12.6, 3.8 * len(alloys)))
    if len(alloys) == 1:
        axes = axes[np.newaxis, :]

    for r_i, alloy in enumerate(alloys):
        df_a, info = alloy_infos[alloy]
        lo, hi, rng = info["lo"], info["hi"], info["rng"]
        p_grid = np.linspace(lo[0], hi[0], grid_res)
        v_grid = np.linspace(lo[1], hi[1], grid_res)
        PP, VV = np.meshgrid(p_grid, v_grid)
        h_med = float(df_a["h_mm"].median())
        l_med = float(df_a["l_mm"].median())
        G_raw = np.column_stack([
            PP.ravel(), VV.ravel(),
            np.full(PP.size, h_med), np.full(PP.size, l_med),
        ])
        G_n = np.clip((G_raw - lo) / rng, 0.0, 1.0)
        mu_z, sd_z = gp_predict_np(info["model"], info["y_mu"], info["y_sd"], G_n, observation_noise=False)
        thr_z = float(rd_to_logit(np.array([rd_threshold]))[0])
        pof = compute_pof(mu_z, sd_z, thr_z)
        mu = logit_to_rd(mu_z)
        sd = 0.5 * (logit_to_rd(mu_z + 1.95996 * sd_z) - logit_to_rd(mu_z - 1.95996 * sd_z)) / 1.95996

        panels = [
            (mu.reshape(PP.shape), "viridis", r"$\mu_{\mathrm{RD}}$ (%)", f"{alloy}: Mean RD ($h={h_med:.3f}, l={l_med:.3f}$ mm)", None),
            (sd.reshape(PP.shape), "magma", r"Epistemic $\sigma_{\mathrm{RD}}$ (%)", f"{alloy}: Epistemic Std. Dev.", None),
            (pof.reshape(PP.shape), "RdYlGn", rf"$P(\mathrm{{RD}} \geq {rd_threshold:.1f}\%)$", f"{alloy}: Latent PoF ($n={len(df_a)}$)", (0.0, 1.0)),
        ]
        for c_i, (Z, cmap, cblbl, title, vlim) in enumerate(panels):
            ax = axes[r_i, c_i]
            if c_i == 0:
                z_lo = float(np.floor(Z.min() * 2.0) / 2.0)
                lvls = np.linspace(z_lo, 100.0, 20)
                im = ax.contourf(VV, PP, np.clip(Z, z_lo, 100.0), levels=lvls, cmap=cmap, vmin=z_lo, vmax=100.0)
            elif vlim:
                lvls = np.linspace(vlim[0], vlim[1], 21)
                im = ax.contourf(VV, PP, np.clip(Z, vlim[0], vlim[1]), levels=lvls, cmap=cmap, vmin=vlim[0], vmax=vlim[1])
            else:
                im = ax.contourf(VV, PP, Z, levels=20, cmap=cmap)
            ax.scatter(df_a["v_mm_s"], df_a["P_W"], c="white", s=9, alpha=0.65, edgecolors="black", linewidth=0.3)
            if c_i == 2:
                try:
                    cs = ax.contour(VV, PP, Z, levels=[0.5, 0.9], colors=["black", "#0000FF"], linewidths=1.2)
                    ax.clabel(cs, fmt="%.1f", fontsize=7)
                except Exception:
                    pass
            ax.set_xlabel("Scan Speed, $v$ (mm/s)")
            ax.set_ylabel("Laser Power, $P$ (W)")
            ax.set_title(title)
            cb = fig.colorbar(im, ax=ax, label=cblbl)
            if c_i == 0:
                z_start = int(np.ceil(z_lo / 2.0) * 2)
                cb.set_ticks(np.arange(z_start, 101, 2))

    fig.tight_layout()
    save_figure(fig, out_dir / "fig09_printability_maps_fe_alloys")


def plot_fig10_closed_loop(res_dens: dict, res_mech: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2))
    colors = {"Random": "#7F7F7F", "Unconstrained_LogEI": "#D55E00", "Constrained_BO": "#0072B2"}
    labels = {"Random": "Random Sampling", "Unconstrained_LogEI": "Unconstrained LogEI", "Constrained_BO": "Constrained BO (EI x PoF)"}

    for row_i, (res, title_p, obj_lbl) in enumerate([
        (res_dens, f"316L Density Pool ($n={res_dens['n_pool']}$, feas={res_dens['true_feasible_pct']:.1f}%)", "Best Feasible Build Rate (mm$^3$/s)"),
        (res_mech, f"Dovgyy v1.1 Strength-Ductility ($n={res_mech['n_pool']}$, feas={res_mech['true_feasible_pct']:.1f}%)", "Best Feasible UTS (MPa)"),
    ]):
        iters = np.arange(res["best_feas_hist"]["Random"].shape[1])
        for s in ["Random", "Unconstrained_LogEI", "Constrained_BO"]:
            bh = res["best_feas_hist"][s]
            fh = res["feas_rate_hist"][s] * 100.0
            for ax, arr in [(axes[row_i, 0], bh), (axes[row_i, 1], fh)]:
                med = np.median(arr, axis=0)
                q25, q75 = np.percentile(arr, [25, 75], axis=0)
                ax.plot(iters, med, color=colors[s], linewidth=1.8, label=labels[s])
                ax.fill_between(iters, q25, q75, color=colors[s], alpha=0.18)
        axes[row_i, 0].axhline(res["oracle_best_feasible"], color="black", linestyle=":", linewidth=1.0, label="Pool oracle")
        axes[row_i, 0].set_ylabel(obj_lbl)
        axes[row_i, 0].set_xlabel("BO Iteration")
        axes[row_i, 0].set_title(f"({chr(97 + 2 * row_i)}) {title_p}")
        axes[row_i, 1].set_ylabel("Cumulative Feasible Rate (%)")
        axes[row_i, 1].set_xlabel("BO Iteration")
        axes[row_i, 1].set_title(f"({chr(98 + 2 * row_i)}) Cumulative Feasibility (10 Seeds, IQR)")
    axes[0, 0].legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, out_dir / "fig10_closed_loop_bo_convergence")


def plot_fig11_pareto(par_all: dict, par_316: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))
    for ax, par, title in [
        (axes[0], par_all, f"(a) Multi-Alloy UTS--EL Pareto ($n={len(par_all['Y'])}$)"),
        (axes[1], par_316, f"(b) 316L-Only UTS--EL Pareto ($n={len(par_316['Y'])}$)"),
    ]:
        Y = par["Y"]
        ax.scatter(Y[:, 1], Y[:, 0], s=14, alpha=0.45, color="#999999", label="Pool observations")
        tp = Y[par["true_pareto_idx"]]
        tp = tp[np.argsort(tp[:, 1])]
        ax.plot(tp[:, 1], tp[:, 0], "k--", linewidth=1.1, label="True pool Pareto front")
        ax.scatter(tp[:, 1], tp[:, 0], s=32, color="black", marker="s", zorder=3)
        dp = Y[par["disc_pareto_idx"]]
        dp = dp[np.argsort(dp[:, 1])]
        ax.scatter(dp[:, 1], dp[:, 0], s=48, color="#D55E00", edgecolor="black", linewidth=0.5, zorder=4,
                   label=f"BO discovered ({len(par['obs_idx'])} evals, HV={par['hv_hist'][-1]/par['true_hv']:.2%})")
        ax.set_xlabel("Elongation at Fracture (%)")
        ax.set_ylabel("Ultimate Tensile Strength (MPa)")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, out_dir / "fig11_pareto_front_uts_el")


def main() -> None:
    t0 = time.time()
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    seed = int(cfg["project"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_publication_style()

    df_dens = pd.read_parquet(cfg["paths"]["density_featurized"])
    df_mech = pd.read_parquet(cfg["paths"]["mechanical_featurized"])
    tab_dir = Path(cfg["paths"]["tables_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"])
    opt_cfg = cfg["optimization"]
    rd_thr = float(opt_cfg["rd_threshold_pct"])
    pof_min = float(opt_cfg["pof_min_threshold"])
    top_k = int(opt_cfg["top_k_recommendations"])

    # 1. Continuous CBO for Fe-based alloys
    rec_dfs = []
    alloy_infos = {}
    for alloy in opt_cfg["fe_alloys"]:
        df_a = df_dens[df_dens["alloy"] == alloy].reset_index(drop=True)
        recs, info = select_continuous_cbo_recommendations(df_a, rd_thr, pof_min, top_k, seed=seed)
        rec_dfs.append(recs)
        alloy_infos[alloy] = (df_a, info)
        print(f"CBO [{alloy}]: n={len(df_a)}, feasible={info['n_feasible']}/{info['n_candidates']} (in TR), mll={info['mll']:.3f}", flush=True)

    t8 = pd.concat(rec_dfs, ignore_index=True)
    t8.to_csv(tab_dir / "table8_cbo_recommendations_fe_alloys.csv", index=False)
    (tab_dir / "table8_cbo_recommendations_fe_alloys.md").write_text(t8.to_markdown(index=False) + "\n")

    # 2. Closed-loop retrospective benchmark (10 seeds, n_init=12, n_iter=25)
    df_316 = df_dens[df_dens["alloy"] == "316L"].reset_index(drop=True)
    res_dens = run_closed_loop_pool_benchmark(
        X_raw=df_316[["P_W", "v_mm_s", "h_mm", "l_mm"]].to_numpy(dtype=float),
        y_obj=df_316["build_rate_mm3_s"].to_numpy(dtype=float),
        y_con=df_316["RD_pct"].to_numpy(dtype=float),
        con_threshold=rd_thr,
        constraint_logit=True,
        n_seeds=int(opt_cfg["n_seeds_benchmark"]),
        n_init=int(opt_cfg["n_init"]),
        n_iter=int(opt_cfg["n_iterations"]),
        base_seed=seed,
    )
    print(f"Closed-loop density pool done ({time.time()-t0:.1f}s).", flush=True)

    df_m_pool = df_mech.dropna(subset=["UTS_MPa", "EL_pct"]).reset_index(drop=True)
    res_mech = run_closed_loop_pool_benchmark(
        X_raw=df_m_pool[["P_W", "v_mm_s", "h_mm", "l_mm", "VEC", "T_m_rom"]].to_numpy(dtype=float),
        y_obj=df_m_pool["UTS_MPa"].to_numpy(dtype=float),
        y_con=df_m_pool["EL_pct"].to_numpy(dtype=float),
        con_threshold=10.0,
        n_seeds=int(opt_cfg["n_seeds_benchmark"]),
        n_init=int(opt_cfg["n_init"]),
        n_iter=int(opt_cfg["n_iterations"]),
        base_seed=seed,
    )
    print(f"Closed-loop mechanical pool done ({time.time()-t0:.1f}s).", flush=True)

    t9_rows = []
    for pname, res in [("316L_BuildRate_RD>=99%", res_dens), ("MultiAlloy_UTS_EL>=10%", res_mech)]:
        for s in ["Random", "Unconstrained_LogEI", "Constrained_BO"]:
            bf_end = res["best_feas_hist"][s][:, -1]
            fr_end = res["feas_rate_hist"][s][:, -1] * 100.0
            t9_rows.append({
                "pool": pname,
                "n_pool": res["n_pool"],
                "true_feasible_pct": res["true_feasible_pct"],
                "oracle_best_feasible": round(res["oracle_best_feasible"], 3),
                "strategy": s,
                "final_best_feas_median": round(float(np.median(bf_end)), 3),
                "final_best_feas_iqr": round(float(np.percentile(bf_end, 75) - np.percentile(bf_end, 25)), 3),
                "pct_of_oracle_median": round(100.0 * float(np.median(bf_end)) / res["oracle_best_feasible"], 1),
                "final_feas_rate_median_pct": round(float(np.median(fr_end)), 1),
            })
    t9 = pd.DataFrame(t9_rows)
    t9.to_csv(tab_dir / "table9_closed_loop_bo_benchmark.csv", index=False)
    (tab_dir / "table9_closed_loop_bo_benchmark.md").write_text(t9.to_markdown(index=False) + "\n")

    # 3. Multi-objective Pareto front (UTS_MPa vs EL_pct)
    par_all = run_pareto_uts_el(df_m_pool, seed=seed, n_init=16, n_iter=20)
    df_m_316 = df_m_pool[df_m_pool["alloy"] == "316L"].reset_index(drop=True)
    par_316 = run_pareto_uts_el(df_m_316, seed=seed, n_init=12, n_iter=18)

    t10_rows = []
    for tag, par in [("MultiAlloy_Pool", par_all), ("316L_Pool", par_316)]:
        for idx in par["disc_pareto_idx"]:
            r = par["df_sub"].iloc[int(idx)]
            t10_rows.append({
                "pool": tag,
                "alloy": r["alloy"],
                "P_W": round(float(r["P_W"]), 1),
                "v_mm_s": round(float(r["v_mm_s"]), 1),
                "h_mm": round(float(r["h_mm"]), 4),
                "l_mm": round(float(r["l_mm"]), 4),
                "VED_J_mm3": round(float(r["VED_J_mm3"]), 2),
                "UTS_MPa": round(float(r["UTS_MPa"]), 1),
                "EL_pct": round(float(r["EL_pct"]), 2),
                "heat_treated": r["heat_treated"],
                "hv_ratio_final": round(float(par["hv_hist"][-1] / par["true_hv"]), 4),
            })
    t10 = pd.DataFrame(t10_rows).sort_values(["pool", "UTS_MPa"], ascending=[True, False]).reset_index(drop=True)
    t10.to_csv(tab_dir / "table10_pareto_front_candidates.csv", index=False)
    (tab_dir / "table10_pareto_front_candidates.md").write_text(t10.to_markdown(index=False) + "\n")

    plot_fig09_printability_maps(alloy_infos, rd_thr, fig_dir, grid_res=int(opt_cfg["grid_resolution"]))
    plot_fig10_closed_loop(res_dens, res_mech, fig_dir)
    plot_fig11_pareto(par_all, par_316, fig_dir)

    print(f"\nStage 4 completed in {time.time()-t0:.1f}s.")
    print("\n--- Table 8: Top 5 CBO Builds per Fe-Alloy ---")
    print(t8.groupby("alloy").head(5)[["alloy", "rank", "P_W", "v_mm_s", "h_mm", "l_mm", "build_rate_mm3_s", "mu_RD_pct", "sigma_RD_pct", "PoF_RD_ge_99", "nn_exp_RD_pct"]].to_string(index=False))
    print("\n--- Table 9: Closed-Loop BO Benchmark (10 Seeds) ---")
    print(t9.to_string(index=False))
    print(f"\nPareto HV ratios: MultiAlloy={par_all['hv_hist'][-1]/par_all['true_hv']:.4f}, 316L={par_316['hv_hist'][-1]/par_316['true_hv']:.4f}")


if __name__ == "__main__":
    main()
