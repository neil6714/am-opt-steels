"""STAGE 6a: Automated verification suite for am-opt-steels."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.featurization import DESCRIPTOR_COLS, alloy_to_fractions
from src.optimization import compute_pof
from src.surrogates import fit_predict_split_conformal
from src.validation import iter_cv_splits


def test_mass_and_atomic_fraction_conservation() -> None:
    nom = yaml.safe_load(Path("configs/nominal_compositions.yaml").read_text())["alloys"]
    assert len(nom) >= 19
    for alloy, spec in nom.items():
        wf, af = alloy_to_fractions(spec)
        assert abs(sum(wf.values()) - 1.0) < 1e-8, f"wt_frac sum failed for {alloy}"
        assert abs(sum(af.values()) - 1.0) < 1e-8, f"at_frac sum failed for {alloy}"
        assert all(v > 0 for v in wf.values()), f"Non-positive wt_frac for {alloy}"
        assert all(v > 0 for v in af.values()), f"Non-positive at_frac for {alloy}"


def test_curated_physical_bounds() -> None:
    df_d = pd.read_parquet("data/processed/featurized_density.parquet")
    df_m = pd.read_parquet("data/processed/featurized_mechanical.parquet")

    for name, df in [("density", df_d), ("mechanical", df_m)]:
        assert len(df) > 1000, f"{name} unexpectedly small"
        assert (df["P_W"] > 0).all()
        assert (df["v_mm_s"] > 0).all()
        assert (df["h_mm"] > 0).all()
        assert (df["l_mm"] > 0).all()
        assert (df["VED_J_mm3"] > 0).all()
        assert df[DESCRIPTOR_COLS].notna().all().all()
        rd = df["RD_pct"].dropna()
        assert (rd > 0).all() and (rd <= 100.0).all()
        # Verify exact VED identity
        ved_chk = df["P_W"] / (df["v_mm_s"] * df["h_mm"] * df["l_mm"])
        assert np.allclose(df["VED_J_mm3"], ved_chk, rtol=1e-9)

    assert df_m["UTS_MPa"].dropna().gt(0).all()
    assert df_m["YS_MPa"].dropna().gt(0).all()
    assert df_m["EL_pct"].dropna().ge(0).all()


def test_zero_cv_group_leakage() -> None:
    df_d = pd.read_parquet("data/processed/featurized_density.parquet")
    for _, tr, te in iter_cv_splits(df_d, scheme="group_study", n_splits=5, seed=42):
        assert len(set(tr).intersection(set(te))) == 0
        s_tr = set(df_d.iloc[tr]["study_id"])
        s_te = set(df_d.iloc[te]["study_id"])
        assert len(s_tr.intersection(s_te)) == 0, "Study leakage in GroupKFold!"

    for _, tr, te in iter_cv_splits(df_d, scheme="loao", seed=42):
        a_tr = set(df_d.iloc[tr]["alloy"])
        a_te = set(df_d.iloc[te]["alloy"])
        assert len(a_tr.intersection(a_te)) == 0, "Alloy leakage in LOAO!"


def test_seed_determinism() -> None:
    df_d = pd.read_parquet("data/processed/featurized_density.parquet").head(120)
    X = df_d[["P_W", "v_mm_s", "h_mm", "l_mm"]].to_numpy(dtype=float)
    y = df_d["RD_pct"].to_numpy(dtype=float)
    p1, s1, _ = fit_predict_split_conformal("XGBoost", X[:90], y[:90], X[90:], seed=42)
    p2, s2, _ = fit_predict_split_conformal("XGBoost", X[:90], y[:90], X[90:], seed=42)
    assert np.allclose(p1, p2, rtol=0, atol=1e-12)
    assert np.allclose(s1, s2, rtol=0, atol=1e-12)


def test_pof_bounds_and_monotonicity() -> None:
    mu = np.array([90.0, 95.0, 99.0, 100.0, 105.0])
    sd = np.array([0.5, 2.0, 1.0, 1.0, 0.5])
    pof = compute_pof(mu, sd, threshold=99.0)
    assert np.all((pof >= 0.0) & (pof <= 1.0))
    assert abs(pof[2] - 0.5) < 1e-6
    assert pof[4] > pof[3] > pof[2] > pof[0]


def test_outputs_non_empty() -> None:
    expected_tables = [
        "table1_dataset_summary.csv",
        "table2_ved_non_uniqueness.csv",
        "table3_iso_ved_matched_pairs.csv",
        "table4_surrogate_benchmark_5fold.csv",
        "table5_surrogate_benchmark_group_loao.csv",
        "table6_wilcoxon_ablation_tests.csv",
        "table7_mechanical_surrogate_benchmark.csv",
        "table8_cbo_recommendations_fe_alloys.csv",
        "table9_closed_loop_bo_benchmark.csv",
        "table10_pareto_front_candidates.csv",
        "table11_fe_alloy_feasible_windows.csv",
        "table12_shap_vs_gp_ard.csv",
    ]
    for t in expected_tables:
        p = Path("outputs/tables") / t
        assert p.exists() and p.stat().st_size > 50, f"Missing/empty table: {p}"

    for i in range(1, 16):
        pngs = list(Path("outputs/figures").glob(f"fig{i:02d}_*.png"))
        pdfs = list(Path("outputs/figures").glob(f"fig{i:02d}_*.pdf"))
        assert len(pngs) == 1 and pngs[0].stat().st_size > 5000, f"Missing PNG fig{i:02d}"
        assert len(pdfs) == 1 and pdfs[0].stat().st_size > 5000, f"Missing PDF fig{i:02d}"
