# `am-opt-steels`

**Uncertainty-Aware Process-Composition Optimization for Laser Powder Bed Fusion (LPBF) of Specialty Steels**

A reproducible Python/ML framework quantifying why scalar Volumetric Energy Density (VED) fails in LPBF, benchmarking full-fold probabilistic surrogates across 19 alloy chemistries, and applying logit-bounded Constrained Bayesian Optimization (CBO) inside a data trust region to maximize build rate and strength-ductility trade-offs from two SHA-256-verified public datasets.

- **Full technical report:** [`outputs/reports/final_scientific_report.md`](outputs/reports/final_scientific_report.md)
- **All tables (`table1`-`table12`):** [`outputs/tables/`](outputs/tables/)
- **All figures (`fig01`-`fig15`, PNG + PDF):** [`outputs/figures/`](outputs/figures/)

---

## Materials Science Foundations

In **LPBF**, laser power `P` [W], scan speed `v` [mm/s], hatch spacing `h` [mm], and layer thickness `l` [mm] govern melt-pool physics and three defect regimes:

- **Lack-of-fusion (LoF):** insufficient melt depth or lateral overlap leaves irregular voids with unmelted powder.
- **Keyhole porosity:** excessive irradiance induces deep vapor cavities that trap gas bubbles upon collapse.
- **Balling:** very high `v` and elongated `P/v` melt tracks break into discontinuous droplets via Plateau-Rayleigh instability.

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
- **Fair full-fold surrogates & UQ:** `RidgeCV`, `RandomForestRegressor`, and `XGBRegressor` use **exact exchangeable split conformal prediction** (`α = 0.05`, predicting with the same proper-train estimator that calibrated `q_hat`; `sigma_eq = q_hat / 1.96` used strictly as a Gaussian-equivalent approximation for unified NLPD comparison). BoTorch **`SingleTaskGP`** (Matérn-5/2 ARD kernel, MLL-optimized) trains on **100% of every training fold** (`gp_max_train_samples = 2000`, zero subsampling handicap).
- **Logit-bounded Constrained & Multi-Objective BO:** Density GP targets are modeled in **logit space** (`logit(RD/100)`, `eps = 1e-4`) so all posterior means and 95% intervals remain strictly inside `(0, 100)%`. BO evaluates the **epistemic latent posterior** (`observation_noise=False`) inside a normalized Euclidean data **trust region (`nn_dist ≤ 0.25`)**:

$$
\text{PoF}(x) = P(\text{RD}(x) \geq 99.0\%) = 1 - \Phi\!\left(\frac{\text{logit}(0.99) - \mu_z(x)}{\sigma_z(x)}\right)
$$

The 10-seed closed-loop benchmark (`n_init = 12`, `n_iter = 25`) compares Random Sampling, BoTorch analytic **`LogExpectedImprovement`** (`Unconstrained_LogEI`), and Constrained BO (`log EI + log PoF`). Multi-objective `UTS-EL` Pareto optimization uses augmented-Chebyshev ParEGO tracking hypervolume ratio.
- **Interpretability:** Compares XGBoost `TreeExplainer` SHAP attributions against GP ARD inverse lengthscales (`1/ℓ`).

---

## Datasets & Provenance

Raw Excel files are audited read-only without cross-dataset merging ([`schema_audit.md`](outputs/reports/schema_audit.md), [`curation_report.md`](outputs/reports/curation_report.md)). Rows with unphysical LPBF layer thickness (`l_mm > 0.10 mm`, likely unit-entry errors: 25 rows in Barrionuevo and 16 in Dovgyy) are filtered during curation and logged.

| Dataset | DOI | SHA-256 (prefix) | Raw → Curated Rows | Alloys | Targets |
|---|---|---|---:|---:|---|
| Barrionuevo et al. (2025) | [`10.7910/DVN/VPBQK8`](https://doi.org/10.7910/DVN/VPBQK8) | `de80f4a0acdbf3c8...` | 1,579 → 1,554 | 6 | `RD_pct` |
| Dovgyy et al. (v1.1) | [`10.5281/zenodo.6514897`](https://doi.org/10.5281/zenodo.6514897) | `75ac50ee98ce42dc...` | 2,187 → 1,753 | 17 | `RD_pct` (1420), `UTS` (614), `YS` (561), `EL` (609), `HV` (356), `E` (154), Fatigue (199) |

---

## Key Empirical Results

### 1. The Energy-Density Trap (`±5%` Nominal VED Bins)

| Alloy | n | Median ΔRD | Max ΔRD | Bins > 2% ΔRD | Spearman ρ(VED, RD) |
|---|---:|---:|---:|---:|---:|
| `AlSi10Mg` | 353 | 9.20% | 25.50% | 92.6% | -0.002 |
| `316L` | 349 | 11.20% | 33.66% | 100.0% | 0.217 |
| `18Ni300` | 292 | 7.33% | 16.76% | 93.8% | 0.176 |
| `IN718` | 241 | 3.51% | 10.70% | 83.3% | 0.368 |
| `Ti6Al4V` | 181 | 9.78% | 46.10% | 94.7% | 0.014 |
| `CuCrZr` | 138 | 6.28% | 17.50% | 84.2% | -0.013 |

In `316L`, identical nominal VED (`52.08 J/mm³`) yields **`66.18%` vs. `99.84%` RD** (`ΔRD = 33.66%`); strictly within the same study, `316L` still reaches `ΔRD = 17.60%` across `448` iso-VED pairs (`table3_iso_ved_matched_pairs.csv`).

![Energy-density trap across alloys](outputs/figures/fig03_energy_density_trap_bins.png)

### 2. Full-Fold Surrogate Benchmark & Ablation (`RD_pct`, `n = 1554`, 5-Fold CV)

| Tier | Model | RMSE (%) | R² | Spearman ρ | NLPD | PICP₉₅ | MPIW₉₅ (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `A_VED_only` | SingleTaskGP | 4.933 | 0.199 | 0.232 | 3.016 | 0.943 | 19.28 |
| `A_VED_only` | XGBoost | 5.110 | 0.140 | 0.324 | 3.063 | 0.953 | 22.23 |
| `A_VED_only` | RandomForest | 5.431 | 0.029 | 0.356 | 3.120 | 0.947 | 21.38 |
| `B_Process` | SingleTaskGP | 3.907 | 0.497 | 0.632 | 2.737 | 0.936 | 14.18 |
| `B_Process` | XGBoost | 3.736 | 0.541 | 0.657 | 2.756 | 0.952 | 15.50 |
| `B_Process` | RandomForest | 3.753 | 0.536 | 0.692 | 2.768 | 0.955 | 17.09 |
| `C_Process_Comp` | SingleTaskGP | 3.487 | 0.600 | 0.725 | 2.637 | 0.941 | 12.87 |
| `C_Process_Comp` | XGBoost | 3.369 | 0.626 | 0.726 | 2.651 | 0.954 | 14.21 |
| `C_Process_Comp` | RandomForest | 3.547 | 0.586 | 0.742 | 2.716 | 0.958 | 16.69 |
| `D_Process_Comp_Context` | SingleTaskGP | 2.297 | 0.826 | 0.842 | 2.123 | 0.940 | 8.35 |
| `D_Process_Comp_Context` | XGBoost | 2.748 | 0.751 | 0.812 | 2.447 | 0.947 | 11.50 |
| `D_Process_Comp_Context` | RandomForest | 2.996 | 0.705 | 0.807 | 2.526 | 0.952 | 12.82 |

With full-fold training (`max_train = None`), **`SingleTaskGP` leads Tier D (`R² = 0.826`, `RMSE = 2.297%`, `NLPD = 2.123`, `MPIW₉₅ = 8.35%`)**, outperforming XGBoost (`R² = 0.752`, `RMSE = 2.748%`) and RandomForest (`R² = 0.705`, `RMSE = 2.996%`). Paired Wilcoxon tests show statistically significant error reductions from Tier A → B (`p = 5.32e-63` GP, `2.56e-49` XGB, `3.75e-46` RF) and Tier B → C (`p ≤ 1.97e-19`). Full table including `Ridge` and fold SDs: [`table4_surrogate_benchmark_5fold.md`](outputs/tables/table4_surrogate_benchmark_5fold.md).

![Feature tier ablation](outputs/figures/fig05_feature_tier_ablation.png)

### 3. Extrapolation Audit (`GroupKFold` by Study & `LOAO`, Tier C)

| Scheme | Model | RMSE (%) | R² | Spearman ρ | PICP₉₅ |
|---|---|---:|---:|---:|---:|
| `group_study` | SingleTaskGP | 5.479 | 0.012 | 0.352 | 0.876 |
| `group_study` | RandomForest | 5.617 | -0.039 | 0.374 | 0.857 |
| `group_study` | XGBoost | 5.786 | -0.102 | 0.359 | 0.846 |
| `group_study` | Ridge | 6.069 | -0.212 | 0.192 | 0.898 |
| `loao` | RandomForest | 5.457 | 0.020 | 0.251 | 0.894 |
| `loao` | XGBoost | 5.967 | -0.172 | 0.093 | 0.849 |
| `loao` | SingleTaskGP | 5.979 | -0.177 | 0.207 | 0.908 |
| `loao` | Ridge | 8.460 | -1.357 | 0.021 | 0.763 |

Drops from in-distribution `R² = 0.59-0.83` to `≤ 0.020` in Tier C (and Tier D `group_study` `R² = -0.401` GP, `-0.091` XGB) indicate large inter-laboratory offsets (optics, powder lot, porosity metrology). High 5-fold Tier D scores therefore capture laboratory/equipment context rather than universal cross-lab physics.

![LOAO generalization audit](outputs/figures/fig08_loao_generalization.png)

### 4. Mechanical Property Surrogates (Dovgyy v1.1, 5-Fold CV, Tier C)

| Target | n | Best Model | RMSE | R² | Spearman ρ | PICP₉₅ |
|---|---:|---|---:|---:|---:|---:|
| `UTS_MPa` | 614 | RandomForest | 131.42 | 0.872 | 0.925 | 0.958 |
| `YS_MPa` | 561 | RandomForest | 130.57 | 0.861 | 0.931 | 0.932 |
| `EL_pct` | 609 | SingleTaskGP | 9.13 | 0.767 | 0.827 | 0.919 |

### 5. Logit-Bounded Constrained BO & Pareto Optimization

| Pool | Strategy | Final Best Feasible (% oracle) | Cumulative Feasible Rate |
|---|---|---:|---:|
| `316L_BuildRate_RD>=99%` | Random | 6.48 (81.8%) | 21.6% |
| `316L_BuildRate_RD>=99%` | Unconstrained_LogEI | 7.92 (100.0%) | 20.3% |
| `316L_BuildRate_RD>=99%` | Constrained_BO | 7.92 (100.0%) | 24.3% |
| `MultiAlloy_UTS_EL>=10%` | Random | 1378.00 (84.0%) | 52.7% |
| `MultiAlloy_UTS_EL>=10%` | Unconstrained_LogEI | 1392.00 (84.9%) | 59.5% |
| `MultiAlloy_UTS_EL>=10%` | Constrained_BO | 1420.00 (86.6%) | 64.9% |

- **Continuous trust-region CBO (`table8`):** Both Fe alloys satisfy strict `PoF ≥ 0.90` inside the data trust region (`nn_dist ≤ 0.25`) with all posterior means strictly `< 100%`:
  - **`316L`:** `255/5,543` TR candidates feasible; rank-1 `P = 277.0 W`, `v = 1529.4 mm/s`, `h = 0.1214 mm`, `l = 0.0364 mm`, build rate **`6.755 mm³/s`**, `μ_RD = 99.674%`, `PoF = 0.9003`, nearest-neighbor real build `RD = 99.87%`.
  - **`18Ni300`:** `1,317/5,262` TR candidates feasible; rank-1 `P = 431.1 W`, `v = 1260.5 mm/s`, `h = 0.1088 mm`, `l = 0.0645 mm`, build rate **`8.849 mm³/s`**, `μ_RD = 99.681%`, `PoF = 0.9045`, nearest-neighbor real build `RD = 99.70%`.
- **Closed-loop advantage:** With epistemic `observation_noise=False` and real BoTorch `LogExpectedImprovement`, `Constrained_BO` beats both Random and `Unconstrained_LogEI` on **both** pools (`MultiAlloy_UTS_EL`: `1420.0 MPa` vs. `1378.0 MPa` Random, feasibility rate **`64.9%` vs. `52.7%`**).
- **Pareto Front (`UTS-EL`, `table10`):** Hypervolume ratio reached **`99.17%`** (`316L_Pool`, 30 evals) and **`68.97%`** (`MultiAlloy_Pool`, 36 evals).

![Fe-alloy printability maps](outputs/figures/fig09_printability_maps_fe_alloys.png)

![Closed-loop BO convergence](outputs/figures/fig10_closed_loop_bo_convergence.png)

### 6. Interpretability & Empirical Fe-Alloy Feasible Windows (`RD ≥ 99.0%`)

- **SHAP vs. GP ARD:** Rank agreement **Spearman `ρ = 0.5879` (`p = 0.03459`)**. The four process variables drive **`81.4%`** of XGBoost SHAP attribution and **`90.9%`** of GP ARD relevance (`1/ℓ`).

![SHAP vs GP ARD relevance](outputs/figures/fig14_shap_vs_gp_ard.png)

| Dataset | Alloy | Feasible n (%) | P [W] | v [mm/s] | h [mm] | l [mm] | VED [J/mm³] | Build Rate [mm³/s] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Barrionuevo2025 | `316L` | 86 (24.6%) | 200 | 700 | 0.100 | 0.030 | 82.18 | 2.16 |
| Barrionuevo2025 | `18Ni300` | 154 (52.7%) | 250 | 792 | 0.110 | 0.040 | 70.40 | 3.90 |
| Dovgyy2022_v1.1 | `316L` | 148 (48.1%) | 300 | 1000 | 0.105 | 0.050 | 83.33 | 3.84 |

*(Values are medians; full `[P10, P90]` windows in [`table11_fe_alloy_feasible_windows.md`](outputs/tables/table11_fe_alloy_feasible_windows.md).)*

---

## Limitations

1. **Nominal compositions:** Descriptors use ASTM/AMS/EN specifications or molar formulas, not lot-specific ICP-OES/XRF chemistry or interstitial O/N/C pickup.
2. **Rule-of-mixtures proxies:** `T_m_rom` and `k_rom_W_mK` omit mixing enthalpies, latent heat, temperature-dependent conductivity, and laser absorptivity; GP ARD assigns large lengthscales (`21-66`) to several collinear nominal descriptors.
3. **Inter-laboratory confounding:** Study-to-study shifts constrain cross-lab `GroupKFold`/`LOAO` point accuracy (`R² ≤ 0.020` Tier C), so high in-distribution Tier D scores depend partly on laboratory/equipment context.
4. **Conformal NLPD approximation & missing labels:** Constant-width split-conformal intervals are converted to `sigma_eq = q_hat / 1.96` solely for comparative Gaussian NLPD reporting. Neither public dataset provides EBSD texture, magnetic properties, or residual stress.

---

## Quickstart & Structure

```bash
pip install -r requirements.txt
python run_all.py --stage all   # stages: all|audit|curate|eda|models|bo|interpret
pytest -v                       # 6 passed in 6.02s (see outputs/reports/pytest_results.txt)
```

```text
am-opt-steels/
├── configs/       # config.yaml (seed=42, gp_max_train_samples=2000), nominal_compositions.yaml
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
