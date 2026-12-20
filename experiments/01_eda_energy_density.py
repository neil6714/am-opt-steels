"""STAGE 2: Exploratory data analysis and VED non-uniqueness quantification."""
from __future__ import annotations

import os
import random
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from src.plotting import ALLOY_COLORS, PALETTE, save_figure, set_publication_style


def build_table1_summary(df_dens: pd.DataFrame, df_mech: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, df in [("Barrionuevo2025_Density", df_dens), ("Dovgyy2022_Mechanical", df_mech)]:
        for alloy, g in df.groupby("alloy"):
            rd = g["RD_pct"].dropna()
            rows.append({
                "dataset": name,
                "alloy": alloy,
                "n_rows": int(len(g)),
                "n_studies": int(g["study_id"].nunique()),
                "P_W_range": f"{g['P_W'].min():.0f}--{g['P_W'].max():.0f}",
                "v_mm_s_range": f"{g['v_mm_s'].min():.0f}--{g['v_mm_s'].max():.0f}",
                "h_mm_range": f"{g['h_mm'].min():.3f}--{g['h_mm'].max():.3f}",
                "l_mm_range": f"{g['l_mm'].min():.3f}--{g['l_mm'].max():.3f}",
                "VED_J_mm3_median": round(float(g["VED_J_mm3"].median()), 2),
                "VED_J_mm3_iqr": round(float(g["VED_J_mm3"].quantile(0.75) - g["VED_J_mm3"].quantile(0.25)), 2),
                "RD_n": int(len(rd)),
                "RD_median_pct": round(float(rd.median()), 2) if len(rd) else np.nan,
                "RD_min_pct": round(float(rd.min()), 2) if len(rd) else np.nan,
                "RD_max_pct": round(float(rd.max()), 2) if len(rd) else np.nan,
                "n_UTS": int(g["UTS_MPa"].notna().sum()) if "UTS_MPa" in g.columns else 0,
                "n_YS": int(g["YS_MPa"].notna().sum()) if "YS_MPa" in g.columns else 0,
                "n_EL": int(g["EL_pct"].notna().sum()) if "EL_pct" in g.columns else 0,
                "n_HV": int(g["hardness_HV"].notna().sum()) if "hardness_HV" in g.columns else 0,
            })
    return pd.DataFrame(rows).sort_values(["dataset", "n_rows"], ascending=[True, False]).reset_index(drop=True)


def analyze_ved_non_uniqueness(
    df_dens: pd.DataFrame,
    rel_halfwidth: float = 0.05,
    min_samples: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify within-alloy RD_pct dispersion inside narrow +/-5% VED bins."""
    summary_rows = []
    pair_rows = []

    for alloy, g in df_dens.groupby("alloy"):
        g = g.sort_values("VED_J_mm3").reset_index(drop=True)
        ved_vals = g["VED_J_mm3"].to_numpy()
        rd_vals = g["RD_pct"].to_numpy()
        # Use logarithmic grid spanning alloy's VED range with step ~ 2*rel_halfwidth
        lo, hi = np.percentile(ved_vals, [2, 98])
        ratio = (1.0 + rel_halfwidth) / (1.0 - rel_halfwidth)
        centers = []
        c = lo * (1.0 + rel_halfwidth)
        while c <= hi:
            centers.append(c)
            c *= ratio

        bin_spreads = []
        bin_stds = []
        bin_iqrs = []
        n_bins_valid = 0
        best_bin = None

        for ctr in centers:
            mask = (ved_vals >= ctr * (1.0 - rel_halfwidth)) & (ved_vals <= ctr * (1.0 + rel_halfwidth))
            if mask.sum() >= min_samples:
                n_bins_valid += 1
                rds = rd_vals[mask]
                spread = float(rds.max() - rds.min())
                std = float(rds.std(ddof=1))
                iqr = float(np.percentile(rds, 75) - np.percentile(rds, 25))
                bin_spreads.append(spread)
                bin_stds.append(std)
                bin_iqrs.append(iqr)
                if best_bin is None or spread > best_bin["spread"]:
                    best_bin = {"center": ctr, "spread": spread, "n": int(mask.sum()), "mask": mask}

                # Collect extreme iso-VED matched pair with distinct P_W and v_mm_s
                sub = g.loc[mask]
                idx_min = sub["RD_pct"].idxmin()
                idx_max = sub["RD_pct"].idxmax()
                r_lo, r_hi = g.loc[idx_min], g.loc[idx_max]
                p_ratio = max(r_lo["P_W"], r_hi["P_W"]) / min(r_lo["P_W"], r_hi["P_W"])
                v_ratio = max(r_lo["v_mm_s"], r_hi["v_mm_s"]) / min(r_lo["v_mm_s"], r_hi["v_mm_s"])
                if spread >= 1.0 and (p_ratio >= 1.15 or v_ratio >= 1.15):
                    rel_diff = 100.0 * abs(r_hi["VED_J_mm3"] - r_lo["VED_J_mm3"]) / (0.5 * (r_hi["VED_J_mm3"] + r_lo["VED_J_mm3"]))
                    pair_rows.append({
                        "alloy": alloy,
                        "ved_bin_center_J_mm3": round(float(ctr), 2),
                        "VED_low_RD": round(float(r_lo["VED_J_mm3"]), 2),
                        "VED_high_RD": round(float(r_hi["VED_J_mm3"]), 2),
                        "ved_rel_diff_pct": round(float(rel_diff), 2),
                        "P_low_W": float(r_lo["P_W"]),
                        "v_low_mm_s": float(r_lo["v_mm_s"]),
                        "h_low_mm": float(r_lo["h_mm"]),
                        "l_low_mm": float(r_lo["l_mm"]),
                        "RD_low_pct": round(float(r_lo["RD_pct"]), 2),
                        "study_low": r_lo["study_id"],
                        "P_high_W": float(r_hi["P_W"]),
                        "v_high_mm_s": float(r_hi["v_mm_s"]),
                        "h_high_mm": float(r_hi["h_mm"]),
                        "l_high_mm": float(r_hi["l_mm"]),
                        "RD_high_pct": round(float(r_hi["RD_pct"]), 2),
                        "study_high": r_hi["study_id"],
                        "delta_RD_pct": round(spread, 2),
                        "P_ratio": round(float(p_ratio), 2),
                        "v_ratio": round(float(v_ratio), 2),
                        "same_study": bool(r_lo["study_id"] == r_hi["study_id"]),
                    })

        # Compute within-study iso-VED check as well (strictly ruling out inter-lab bias alone)
        within_study_spreads = []
        for sid, sg in g.groupby("study_id"):
            if len(sg) < 2:
                continue
            sv = sg["VED_J_mm3"].to_numpy()
            sr = sg["RD_pct"].to_numpy()
            sp = sg["P_W"].to_numpy()
            ssp = sg["v_mm_s"].to_numpy()
            for i in range(len(sg)):
                for j in range(i + 1, len(sg)):
                    denom = 0.5 * (sv[i] + sv[j])
                    if denom > 0 and abs(sv[i] - sv[j]) / denom <= rel_halfwidth:
                        if max(sp[i], sp[j]) / min(sp[i], sp[j]) >= 1.1 or max(ssp[i], ssp[j]) / min(ssp[i], ssp[j]) >= 1.1:
                            within_study_spreads.append(abs(sr[i] - sr[j]))

        rho, pval = spearmanr(ved_vals, rd_vals)
        summary_rows.append({
            "alloy": alloy,
            "n_total": int(len(g)),
            "n_bins_ge_3": int(n_bins_valid),
            "median_bin_RD_range_pct": round(float(np.median(bin_spreads)), 2) if bin_spreads else np.nan,
            "max_bin_RD_range_pct": round(float(np.max(bin_spreads)), 2) if bin_spreads else np.nan,
            "max_bin_VED_J_mm3": round(float(best_bin["center"]), 2) if best_bin else np.nan,
            "max_bin_n": int(best_bin["n"]) if best_bin else 0,
            "median_bin_RD_sd_pct": round(float(np.median(bin_stds)), 2) if bin_stds else np.nan,
            "median_bin_RD_iqr_pct": round(float(np.median(bin_iqrs)), 2) if bin_iqrs else np.nan,
            "pct_bins_range_gt_2pct": round(float(100.0 * np.mean(np.array(bin_spreads) > 2.0)), 1) if bin_spreads else np.nan,
            "n_within_study_iso_ved_pairs": int(len(within_study_spreads)),
            "median_within_study_delta_RD_pct": round(float(np.median(within_study_spreads)), 2) if within_study_spreads else np.nan,
            "max_within_study_delta_RD_pct": round(float(np.max(within_study_spreads)), 2) if within_study_spreads else np.nan,
            "spearman_VED_RD": round(float(rho), 3),
            "spearman_p": float(pval),
        })

    table2 = pd.DataFrame(summary_rows).sort_values("n_total", ascending=False).reset_index(drop=True)
    table3 = pd.DataFrame(pair_rows).sort_values("delta_RD_pct", ascending=False).reset_index(drop=True)
    return table2, table3


def plot_fig01_overview(df_dens: pd.DataFrame, df_mech: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    c_d = df_dens["alloy"].value_counts()
    colors_d = [ALLOY_COLORS.get(a, PALETTE[i % len(PALETTE)]) for i, a in enumerate(c_d.index)]
    axes[0].barh(c_d.index[::-1], c_d.values[::-1], color=colors_d[::-1], edgecolor="black", linewidth=0.5)
    for y, v in enumerate(c_d.values[::-1]):
        axes[0].text(v + 5, y, f"{v}", va="center", fontsize=8)
    axes[0].set_xlabel("Number of observations ($n$)")
    axes[0].set_title(f"(a) Barrionuevo et al. (2025) Density ($n={len(df_dens)}$)")
    axes[0].set_xlim(0, c_d.max() * 1.16)

    c_m = df_mech["alloy"].value_counts().head(10)
    colors_m = [ALLOY_COLORS.get(a, PALETTE[i % len(PALETTE)]) for i, a in enumerate(c_m.index)]
    axes[1].barh(c_m.index[::-1], c_m.values[::-1], color=colors_m[::-1], edgecolor="black", linewidth=0.5)
    for y, v in enumerate(c_m.values[::-1]):
        axes[1].text(v + 8, y, f"{v}", va="center", fontsize=8)
    axes[1].set_xlabel("Number of observations ($n$)")
    axes[1].set_title(f"(b) Dovgyy et al. (v1.1) Top 10 Alloys ($n={len(df_mech)}$ total)")
    axes[1].set_xlim(0, c_m.max() * 1.16)

    fig.tight_layout()
    save_figure(fig, out_dir / "fig01_dataset_overview")


def plot_fig02_ved_vs_rd(df_dens: pd.DataFrame, out_dir: Path) -> None:
    alloys = ["316L", "18Ni300", "IN718", "Ti6Al4V", "AlSi10Mg", "CuCrZr"]
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.0), sharey=True)
    for ax, alloy in zip(axes.flat, alloys):
        g = df_dens[df_dens["alloy"] == alloy]
        sc = ax.scatter(
            g["VED_J_mm3"], g["RD_pct"], c=np.log10(g["P_W"]),
            cmap="viridis", s=20, alpha=0.82, edgecolors="none",
        )
        ax.axhline(99.0, color="#B22222", linestyle="--", linewidth=0.9, label="RD = 99.0%")
        ax.set_xscale("log")
        if ax in axes[1, :]:
            ax.set_xlabel("VED (J/mm$^3$)")
        ax.set_title(f"{alloy} ($n={len(g)}$, studies={g['study_id'].nunique()})", pad=6)
        rho, _ = spearmanr(g["VED_J_mm3"], g["RD_pct"])
        ax.text(0.04, 0.06, rf"$\rho_s = {rho:.2f}$", transform=ax.transAxes,
                fontsize=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85))
    for ax in axes[:, 0]:
        ax.set_ylabel("Relative Density (%)")
    axes[0, 0].legend(loc="lower right", fontsize=7.5)
    fig.subplots_adjust(left=0.07, right=0.87, bottom=0.10, top=0.88, hspace=0.36, wspace=0.14)
    cbar_ax = fig.add_axes([0.895, 0.14, 0.018, 0.70])
    cbar = fig.colorbar(sc, cax=cbar_ax)
    cbar.set_label(r"$\log_{10}(P / \mathrm{W})$")
    fig.suptitle("Relative Density vs. Nominal VED Across Six LPBF Alloys (Barrionuevo et al., 2025)", y=0.96, fontsize=11.5, fontweight="bold")
    save_figure(fig, out_dir / "fig02_ved_vs_rd_scatter")


def plot_fig03_energy_density_trap(df_dens: pd.DataFrame, table2: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # Panel (a): Within-alloy max and median RD spread in +/-5% VED bins
    t2 = table2.sort_values("max_bin_RD_range_pct", ascending=True)
    y = np.arange(len(t2))
    h = 0.36
    axes[0].barh(y - h / 2, t2["median_bin_RD_range_pct"], height=h, color="#0072B2", label=r"Median bin $\Delta$RD")
    axes[0].barh(y + h / 2, t2["max_bin_RD_range_pct"], height=h, color="#D55E00", label=r"Maximum bin $\Delta$RD")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{a} (n={n})" for a, n in zip(t2["alloy"], t2["n_total"])])
    axes[0].set_xlabel(r"Within-bin Relative Density Range, $\Delta$RD (%)")
    axes[0].set_title(r"(a) RD Spread Inside $\pm$5% Nominal VED Bins")
    axes[0].legend(loc="lower right")

    # Panel (b): Deep-dive into 316L and 18Ni300 narrow iso-VED slice showing P vs v divergence
    for alloy, marker in [("316L", "o"), ("18Ni300", "s")]:
        row = table2.loc[table2["alloy"] == alloy].iloc[0]
        ctr = row["max_bin_VED_J_mm3"]
        sub = df_dens[(df_dens["alloy"] == alloy) & (df_dens["VED_J_mm3"].between(0.95 * ctr, 1.05 * ctr))]
        sc = axes[1].scatter(
            sub["v_mm_s"], sub["P_W"], c=sub["RD_pct"], cmap="RdYlGn",
            vmin=85, vmax=100, s=60, marker=marker, edgecolors="black", linewidth=0.6,
            label=rf"{alloy}: VED={ctr:.1f}$\pm$5% ($n={len(sub)}$)",
        )
    axes[1].set_xlabel("Scan Speed, $v$ (mm/s)")
    axes[1].set_ylabel("Laser Power, $P$ (W)")
    axes[1].set_title("(b) Divergent RD at Nearly Identical VED (Peak-Spread Bins)")
    axes[1].legend(loc="upper left", fontsize=7.5)
    cb = fig.colorbar(sc, ax=axes[1])
    cb.set_label("Relative Density (%)")

    fig.tight_layout()
    save_figure(fig, out_dir / "fig03_energy_density_trap_bins")


def plot_fig04_process_space(df_dens: pd.DataFrame, df_mech: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    sc1 = axes[0].scatter(
        df_dens["v_mm_s"], df_dens["P_W"], c=df_dens["RD_pct"],
        cmap="viridis", vmin=80, vmax=100, s=16, alpha=0.75,
    )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Scan Speed, $v$ (mm/s)")
    axes[0].set_ylabel("Laser Power, $P$ (W)")
    axes[0].set_title(f"(a) Density Pool Process Space ($n={len(df_dens)}$)")
    cb1 = fig.colorbar(sc1, ax=axes[0])
    cb1.set_label("RD (%)")

    sub_m = df_mech.dropna(subset=["UTS_MPa", "EL_pct"])
    sc2 = axes[1].scatter(
        sub_m["EL_pct"], sub_m["UTS_MPa"], c=sub_m["VED_J_mm3"].clip(upper=200),
        cmap="plasma", s=18, alpha=0.78,
    )
    axes[1].set_xlabel("Elongation at Fracture (%)")
    axes[1].set_ylabel("Ultimate Tensile Strength (MPa)")
    axes[1].set_title(f"(b) Strength--Ductility Space (Dovgyy v1.1, $n={len(sub_m)}$)")
    cb2 = fig.colorbar(sc2, ax=axes[1])
    cb2.set_label("VED (J/mm$^3$, clipped 200)")

    fig.tight_layout()
    save_figure(fig, out_dir / "fig04_process_parameter_space")


def main() -> None:
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    seed = int(cfg["project"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    set_publication_style()

    df_dens = pd.read_parquet(cfg["paths"]["density_featurized"])
    df_mech = pd.read_parquet(cfg["paths"]["mechanical_featurized"])
    tab_dir = Path(cfg["paths"]["tables_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"])
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    t1 = build_table1_summary(df_dens, df_mech)
    t1.to_csv(tab_dir / "table1_dataset_summary.csv", index=False)
    (tab_dir / "table1_dataset_summary.md").write_text(t1.to_markdown(index=False) + "\n")

    t2, t3 = analyze_ved_non_uniqueness(
        df_dens,
        rel_halfwidth=float(cfg["eda"]["ved_bin_rel_halfwidth"]),
        min_samples=int(cfg["eda"]["ved_min_samples_per_bin"]),
    )
    t2.to_csv(tab_dir / "table2_ved_non_uniqueness.csv", index=False)
    (tab_dir / "table2_ved_non_uniqueness.md").write_text(t2.to_markdown(index=False) + "\n")
    t3.to_csv(tab_dir / "table3_iso_ved_matched_pairs.csv", index=False)

    plot_fig01_overview(df_dens, df_mech, fig_dir)
    plot_fig02_ved_vs_rd(df_dens, fig_dir)
    plot_fig03_energy_density_trap(df_dens, t2, fig_dir)
    plot_fig04_process_space(df_dens, df_mech, fig_dir)

    print("Saved table1, table2, table3 and fig01-fig04 (PNG + PDF).")
    print("\n--- Table 2: VED Non-Uniqueness ---")
    print(t2.to_string(index=False))
    print(f"\nTotal iso-VED matched pairs (delta_RD >= 1.0%): {len(t3)}")
    print("Top 5 iso-VED pairs:")
    print(t3[["alloy", "VED_low_RD", "VED_high_RD", "P_low_W", "v_low_mm_s", "RD_low_pct", "P_high_W", "v_high_mm_s", "RD_high_pct", "delta_RD_pct", "same_study"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
