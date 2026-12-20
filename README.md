# `am-opt-steels`

**Uncertainty-Aware Process-Composition Optimization for Laser Powder Bed Fusion (LPBF) of Specialty Steels**

A reproducible Python/ML framework quantifying why scalar Volumetric Energy Density (VED) fails in LPBF, benchmarking uncertainty-aware surrogates across 19 alloy chemistries, and applying Constrained Bayesian Optimization (CBO) to maximize build rate and strength–ductility trade-offs from two SHA-256-verified public datasets.

- **Full technical report:** [`outputs/reports/final_scientific_report.md`](outputs/reports/final_scientific_report.md)
- **All tables (`table1`–`table12`):** [`outputs/tables/`](outputs/tables/)
- **All figures (`fig01`–`fig15`, PNG + PDF):** [`outputs/figures/`](outputs/figures/)

---

## Materials Science Foundations

In **LPBF**, laser power `P` [W], scan speed `v` [mm/s], hatch spacing `h` [mm], and layer thickness `l` [mm] govern melt-pool physics and three defect regimes:

- **Lack-of-fusion (LoF):** insufficient melt depth or lateral overlap leaves irregular voids with unmelted powder.
- **Keyhole porosity:** excessive irradiance induces deep vapor cavities that trap gas bubbles upon collapse.
- **Balling:** very high `v` and elongated `P/v` melt tracks break into discontinuous droplets via Plateau–Rayleigh instability.

The goal is maximizing **volumetric build rate** inside the conduction-mode window (`RD ≥ 99.0%`):

$$
\dot{V} = v \cdot h \cdot l \quad [\text{mm}^3/\text{s}]
$$

### Why Volumetric Energy Density (VED) Fails

$$
\text{VED} = \frac{P}{v \cdot h \cdot l} \quad [\text{J/mm}^3]
$$

`VED` is used **only as an ablation baseline (Tier A)** because identical VED values produce divergent defect outcomes: doubling both `P` and `v` keeps VED constant while changing peak temperature, melt depth-to-width ratio, recoil pressure, and conduction-vs-keyhole mode. It also omits Péclet scaling, thermal diffusivity `α`, laser absorptivity, and hatch/layer overlap physics.

### Alloy Scope & Physics-Informed Descriptors

Primary Fe-based steels (`316L`, `18Ni300`) are studied alongside Ni-superalloys (`IN718`, `IN625`, `Hastelloy X`), `Ti6Al4V`, `AlSi10Mg`, `CuCrZr`, HEAs, and BMGs. Literature-verified nominal compositions (`configs/nominal_compositions.yaml`, all passing mass and atomic fraction conservation via `pymatgen`) yield 9 descriptors: `r_bar` [Å], `delta_r` [%], `VEC`, `chi_bar`, `delta_chi`, `dS_mix` [J/(mol·K)], `M_bar` [g/mol], `T_m_rom` [K], and `k_rom_W_mK` [W/(m·K)]. Full 19-alloy table: [`data/processed/alloy_descriptors.csv`](data/processed/alloy_descriptors.csv).

---

## ML, UQ & Bayesian Optimization Methodology

- **Leakage-free validation:** All imputers, `StandardScaler`, and `OneHotEncoder` transformers fit strictly inside each training fold. No alloy one-hot encoding is used. Evaluated under 5-fold random `KFold`, 5-fold `GroupKFold` (by normalized DOI/study ID), and `Leave-One-Alloy-Out (LOAO)`.
- **4-tier feature ablation:** `A_VED_only` → `B_Process (P, v, h, l)` → `C_Process_Comp (+9 descriptors)` → `D_Process_Comp_Context (+powder/machine/metrology context)`. Tier gains tested with paired Wilcoxon signed-rank tests on out-of-fold absolute errors.
- **Surrogates & UQ:** `RidgeCV`, `RandomForestRegressor`, and `XGBRegressor` with **split conformal intervals** (`α = 0.05`) versus BoTorch **`SingleTaskGP`** (Matérn-5/2 ARD kernel, MLL-optimized) with analytical Gaussian posterior variance. Scored by `RMSE`, `MAE`, `R²`, Spearman `ρ`, `NLPD`, `PICP_95`, and `MPIW_95`.
- **Constrained & Multi-Objective BO:** Maximizes build rate subject to analytical Probability of Feasibility (`PoF ≥ 0.90`):

$$
\text{PoF}(x) = P(\text{RD}(x) \geq 99.0\%) = 1 - \Phi\!\left(\frac{99.0 - \mu_{\text{RD}}(x)}{\sigma_{\text{RD}}(x)}\right)
$$

Evaluated with a 10-seed retrospective closed-loop benchmark (`n_init = 12`, `n_iter = 25`: Random vs. Unconstrained `qLogEI` vs. Constrained BO `EI × PoF`) and multi-objective `UTS–EL` Pareto optimization (augmented-Chebyshev ParEGO tracking hypervolume ratio).
- **Interpretability:** Compares XGBoost `TreeExplainer` SHAP attributions against GP ARD inverse lengthscales (`1/ℓ`).

---

## Datasets & Provenance

Raw Excel files are audited read-only without cross-dataset merging ([`outputs/reports/schema_audit.md`](outputs/reports/schema_audit.md), [`curation_report.md`](outputs/reports/curation_report.md)).

| Dataset | DOI | SHA-256 (prefix) | Raw → Curated Rows | Alloys | Targets |
|---|---|---|---:|---:|---|
| Barrionuevo et al. (2025) | [`10.7910/DVN/VPBQK8`](https://doi.org/10.7910/DVN/VPBQK8) | `de80f4a0acdbf3c8...` | 1,579 → 1,579 | 6 | `RD_pct` |
| Dovgyy et al. (v1.1) | [`10.5281/zenodo.6514897`](https://doi.org/10.5281/zenodo.6514897) | `75ac50ee98ce42dc...` | 2,187 → 1,769 | 17 | `RD_pct` (1436), `UTS` (615), `YS` (562), `EL` (610), `HV` (356), `E` (154), Fatigue (199) |

---

## Key Empirical Results

### 1. The Energy-Density Trap (`±5%` Nominal VED Bins)

| Alloy | n | Median ΔRD | Max ΔRD | Bins > 2% ΔRD | Spearman ρ(VED, RD) |
|---|---:|---:|---:|---:|---:|
| `316L` | 358 | 10.81% | 33.66% | 95.0% | 0.235 |
| `AlSi10Mg` | 353 | 9.20% | 25.50% | 92.6% | -0.002 |
| `18Ni300` | 292 | 7.33% | 16.76% | 93.8% | 0.176 |
| `IN718` | 241 | 3.51% | 10.70% | 83.3% | 0.368 |
| `Ti6Al4V` | 197 | 9.88% | 46.10% | 94.7% | 0.019 |
| `CuCrZr` | 138 | 6.28% | 17.50% | 84.2% | -0.013 |

In `316L`, identical nominal VED (`52.08 J/mm³`) yields **`66.18%` vs. `99.84%` RD** (`ΔRD = 33.66%`); strictly within the same study, `316L` still reaches `ΔRD = 17.60%` across `448` iso-VED pairs (`table3_iso_ved_matched_pairs.csv`).

![Energy-density trap across alloys](outputs/figures/fig03_energy_density_trap_bins.png)

### 2. Surrogate Benchmark & Feature Ablation (`RD_pct`, `n = 1579`, 5-Fold CV)

| Tier | Model | RMSE (%) | R² | Spearman ρ | NLPD | PICP₉₅ |
|---|---|---:|---:|---:|---:|---:|
| `A_VED_only` | RandomForest | 5.319 | 0.059 | 0.366 | 3.107 | 0.961 |
| `A_VED_only` | XGBoost | 5.081 | 0.141 | 0.312 | 3.055 | 0.948 |
| `A_VED_only` | SingleTaskGP | 4.940 | 0.188 | 0.223 | 3.026 | 0.946 |
| `B_Process` | RandomForest | 3.814 | 0.516 | 0.735 | 2.806 | 0.945 |
| `B_Process` | XGBoost | 3.861 | 0.504 | 0.681 | 2.809 | 0.945 |
| `B_Process` | SingleTaskGP | 4.138 | 0.430 | 0.558 | 2.803 | 0.937 |
| `C_Process_Comp` | RandomForest | 3.543 | 0.582 | 0.784 | 2.696 | 0.946 |
| `C_Process_Comp` | XGBoost | 3.600 | 0.569 | 0.744 | 2.717 | 0.950 |
| `C_Process_Comp` | SingleTaskGP | 3.861 | 0.504 | 0.640 | 2.756 | 0.947 |
| `D_Process_Comp_Context` | RandomForest | 2.943 | 0.712 | 0.832 | 2.551 | 0.947 |
| `D_Process_Comp_Context` | XGBoost | 2.723 | 0.753 | 0.822 | 2.469 | 0.951 |
| `D_Process_Comp_Context` | SingleTaskGP | 3.312 | 0.635 | 0.725 | 2.471 | 0.929 |

Paired Wilcoxon tests show statistically significant error reductions from Tier A → B (`p = 9.70e-56` RF, `1.51e-52` XGB, `6.23e-42` GP) and Tier B → C (`p ≤ 4.94e-11`). Full table including `Ridge` and fold SDs: [`table4_surrogate_benchmark_5fold.md`](outputs/tables/table4_surrogate_benchmark_5fold.md).

![Feature tier ablation](outputs/figures/fig05_feature_tier_ablation.png)

### 3. Extrapolation Audit (`GroupKFold` by Study & `LOAO`, Tier C)

| Scheme | Model | RMSE (%) | R² | Spearman ρ | PICP₉₅ |
|---|---|---:|---:|---:|---:|
| `group_study` | RandomForest | 5.392 | 0.032 | 0.405 | 0.880 |
| `group_study` | Ridge | 5.616 | -0.050 | 0.216 | 0.944 |
| `group_study` | SingleTaskGP | 5.622 | -0.052 | 0.301 | 0.901 |
| `group_study` | XGBoost | 5.656 | -0.064 | 0.357 | 0.871 |
| `loao` | RandomForest | 5.485 | -0.001 | 0.231 | 0.883 |
| `loao` | SingleTaskGP | 5.811 | -0.124 | 0.132 | 0.914 |
| `loao` | XGBoost | 5.843 | -0.136 | 0.115 | 0.841 |
| `loao` | Ridge | 8.226 | -1.251 | 0.051 | 0.814 |

Drops from in-distribution `R² = 0.50–0.75` to `≤ 0.032` under study/alloy holdouts indicate large inter-laboratory offsets (optics, powder lot, porosity metrology). Under shift, `SingleTaskGP` preserves better uncertainty coverage (`0.901` / `0.914`) than constant-width conformal XGBoost (`0.871` / `0.841`).

![LOAO generalization audit](outputs/figures/fig08_loao_generalization.png)

### 4. Mechanical Property Surrogates (Dovgyy v1.1, 5-Fold CV, Tier C)

| Target | n | Best Model | RMSE | R² | Spearman ρ | PICP₉₅ |
|---|---:|---|---:|---:|---:|---:|
| `UTS_MPa` | 615 | RandomForest | 124.90 | 0.884 | 0.933 | 0.935 |
| `YS_MPa` | 562 | RandomForest | 125.28 | 0.872 | 0.934 | 0.956 |
| `EL_pct` | 610 | RandomForest | 8.42 | 0.802 | 0.854 | 0.974 |

### 5. Constrained BO & Pareto Optimization

| Pool | Strategy | Final Best Feasible (% oracle) | Cumulative Feasible Rate |
|---|---|---:|---:|
| `316L_BuildRate_RD>=99%` | Random | 4.68 (59.1%) | 24.3% |
| `316L_BuildRate_RD>=99%` | Unconstrained_qLogEI | 7.92 (100.0%) | 27.0% |
| `316L_BuildRate_RD>=99%` | Constrained_BO | 7.92 (100.0%) | 39.2% |
| `MultiAlloy_UTS_EL>=10%` | Random | 1378.00 (84.0%) | 55.4% |
| `MultiAlloy_UTS_EL>=10%` | Unconstrained_qLogEI | 1225.00 (74.7%) | 48.6% |
| `MultiAlloy_UTS_EL>=10%` | Constrained_BO | 1350.50 (82.3%) | 48.6% |

- **Continuous CBO (`table8`):** `18Ni300` yields `10/12,000` strictly feasible candidates (`PoF ≥ 0.90`; rank-1: `P = 126.2 W`, `v = 791.6 mm/s`, `h = 0.0888 mm`, `l = 0.0399 mm`, `2.804 mm³/s`, `PoF = 0.949`, nearest-neighbor `RD = 100.00%`). On `316L`, `0/12,000` meet strict `PoF ≥ 0.90` under multi-study noise (`σ = 5.02%`), indicating that uncertainty limits certification.
- **Pareto Front (`UTS–EL`, `table10`):** Hypervolume ratio reached **`99.41%`** (`316L_Pool`, 30 evals) and **`67.65%`** (`MultiAlloy_Pool`, 36 evals).

![Fe-alloy printability maps](outputs/figures/fig09_printability_maps_fe_alloys.png)

![Closed-loop BO convergence](outputs/figures/fig10_closed_loop_bo_convergence.png)

### 6. Interpretability & Empirical Fe-Alloy Feasible Windows (`RD ≥ 99.0%`)

- **SHAP vs. GP ARD:** Rank agreement **Spearman `ρ = 0.6264` (`p = 0.02199`)**. The four process variables drive **`80.4%`** of XGBoost SHAP attribution and **`92.6%`** of GP ARD relevance (`1/ℓ`).

![SHAP vs GP ARD relevance](outputs/figures/fig14_shap_vs_gp_ard.png)

| Dataset | Alloy | Feasible n (%) | P [W] | v [mm/s] | h [mm] | l [mm] | VED [J/mm³] | Build Rate [mm³/s] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Barrionuevo2025 | `316L` | 89 (24.9%) | 200 | 700 | 0.099 | 0.030 | 83.33 | 2.16 |
| Barrionuevo2025 | `18Ni300` | 154 (52.7%) | 250 | 792 | 0.110 | 0.040 | 70.40 | 3.90 |
| Dovgyy2022_v1.1 | `316L` | 148 (48.1%) | 300 | 1000 | 0.105 | 0.050 | 83.33 | 3.84 |

*(Values are medians; full `[P10, P90]` windows in [`table11_fe_alloy_feasible_windows.md`](outputs/tables/table11_fe_alloy_feasible_windows.md).)*

---

## Limitations

1. **Nominal compositions:** Descriptors use ASTM/AMS/EN specifications or molar formulas, not lot-specific ICP-OES/XRF chemistry or interstitial O/N/C pickup.
2. **Rule-of-mixtures proxies:** `T_m_rom` and `k_rom_W_mK` omit mixing enthalpies, latent heat, temperature-dependent conductivity, and laser absorptivity.
3. **Unbounded Gaussian GP & thick-layer corners:** Standard `SingleTaskGP` can predict `μ_RD > 100%` (e.g., `101.66%` on `18Ni300`), and unrestricted `[P2, P98]` bounds in `316L` allow sparse thick-layer prior reversion (`l ≈ 0.34 mm`).
4. **Missing labels & inter-lab shift:** Neither public dataset provides EBSD texture, magnetic properties, or residual stress, and study-to-study shifts constrain cross-lab `GroupKFold`/`LOAO` point accuracy.

---

## Quickstart & Structure

```bash
pip install -r requirements.txt
python run_all.py --stage all   # stages: all|audit|curate|eda|models|bo|interpret
pytest -v                       # 6 passed in 6.31s (see outputs/reports/pytest_results.txt)
```

```text
am-opt-steels/
├── configs/       # config.yaml (seed=42), nominal_compositions.yaml (19 alloys)
├── data/          # raw/ (SHA-256 verified Excel) & processed/ (Parquet + dictionary)
├── src/           # ingestion, featurization, validation, surrogates, optimization, interpretability, plotting
├── experiments/   # 00_audit .. 04_interpretability reproducible stage scripts
├── tests/         # test_pipeline.py (conservation, bounds, leakage, determinism, PoF, artifacts)
├── outputs/       # figures/ (fig01-15 PNG+PDF), tables/ (table1-12), models/, reports/
├── run_all.py     # CLI pipeline driver
└── CITATION.cff   # Software & primary dataset citations
```

## Citations & License

- **Barrionuevo et al. (2025):** DOI [`10.7910/DVN/VPBQK8`](https://doi.org/10.7910/DVN/VPBQK8)
- **Dovgyy et al. (v1.1):** DOI [`10.5281/zenodo.6514897`](https://doi.org/10.5281/zenodo.6514897)

Code is released under the MIT License; source datasets remain under their respective repository licenses.
