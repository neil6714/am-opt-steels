# Final Scientific Report: `am-opt-steels`

**Uncertainty-Aware Process-Composition Optimization Framework for Laser Additive Manufacturing of Specialty Steels**

## 1. Data Provenance and Integrity

Two independent empirical LPBF workbooks were ingested read-only without fabricating or merging rows across sources:

1. **Barrionuevo et al. (2025)** - DOI: `10.7910/DVN/VPBQK8` (`data/raw/dataset.xlsx`, SHA-256: `de80f4a0acdbf3c88ec1d2092145c1430df7370a716fe2df9f85cb4cf71ba32d`).
   - Raw rows: `1579`. After physical bounds filtering (`l_mm <= 0.10 mm` removes `25` thick-layer outliers: `16` `Ti6Al4V`, `9` `316L`): `n = 1554` rows, `6` alloys, `83` normalized DOI studies.
2. **Dovgyy et al. (v1.1)** - DOI: `10.5281/zenodo.6514897` (`data/raw/Process_Parameters_and_Properties_LPBF_v1.1.xlsx`, SHA-256: `75ac50ee98ce42dc9ab046cc27dd971b56919a732d221493b77c197005a20d00`).
   - Raw rows: `2187` (`17` material labels). After positive `(P_W, v_mm_s, h_mm)`, `l_mm <= 0.10 mm` (`16` `Ti6Al4V` rows excluded), and valid-target filtering: `n = 1753` rows, `17` canonical alloys.

All 19 mapped alloys passed mass-fraction and atomic-fraction conservation checks via `pymatgen`.

## 2. Volumetric Energy-Density Trap (`±5%` Bins)

| alloy    |   n_total |   n_bins_ge_3 |   median_bin_RD_range_pct |   max_bin_RD_range_pct |   pct_bins_range_gt_2pct |   n_within_study_iso_ved_pairs |   max_within_study_delta_RD_pct |   spearman_VED_RD |
|:---------|----------:|--------------:|--------------------------:|-----------------------:|-------------------------:|-------------------------------:|--------------------------------:|------------------:|
| AlSi10Mg |       353 |            27 |                      9.2  |                  25.5  |                     92.6 |                            377 |                           10.6  |            -0.002 |
| 316L     |       349 |            19 |                     11.2  |                  33.66 |                    100   |                            448 |                           17.6  |             0.217 |
| 18Ni300  |       292 |            16 |                      7.33 |                  16.76 |                     93.8 |                            349 |                           11.6  |             0.176 |
| IN718    |       241 |            18 |                      3.51 |                  10.7  |                     83.3 |                            393 |                            5.09 |             0.368 |
| Ti6Al4V  |       181 |            19 |                      9.78 |                  46.1  |                     94.7 |                             94 |                            4.45 |             0.014 |
| CuCrZr   |       138 |            19 |                      6.28 |                  17.5  |                     84.2 |                             90 |                            6.28 |            -0.013 |

Total extreme iso-VED matched pairs (`Delta RD >= 1.0%`): `108` (`outputs/tables/table3_iso_ved_matched_pairs.csv`).

## 3. Surrogate Benchmarking and Uncertainty Quantification

### 3.1 Five-Fold CV Density Ablation (Full-Fold `SingleTaskGP`, Exchangeable Split Conformal)

| tier                   | model        |    n |   RMSE |    MAE |     R2 |   Spearman_rho |   NLPD |   PICP_95 |   MPIW_95 |
|:-----------------------|:-------------|-----:|-------:|-------:|-------:|---------------:|-------:|----------:|----------:|
| A_VED_only             | SingleTaskGP | 1554 | 4.9325 | 3.0565 | 0.1991 |         0.232  | 3.0161 |    0.9434 |   19.2793 |
| A_VED_only             | XGBoost      | 1554 | 5.1104 | 3.0856 | 0.1402 |         0.3236 | 3.063  |    0.953  |   22.2268 |
| A_VED_only             | RandomForest | 1554 | 5.431  | 3.1419 | 0.029  |         0.3565 | 3.1201 |    0.9472 |   21.3849 |
| A_VED_only             | Ridge        | 1554 | 5.5092 | 3.4352 | 0.0008 |        -0.0271 | 3.1377 |    0.9575 |   23.0896 |
| B_Process              | XGBoost      | 1554 | 3.7355 | 2.0435 | 0.5406 |         0.6572 | 2.7561 |    0.9517 |   15.4967 |
| B_Process              | RandomForest | 1554 | 3.7532 | 1.9731 | 0.5363 |         0.6923 | 2.7683 |    0.955  |   17.0925 |
| B_Process              | SingleTaskGP | 1554 | 3.907  | 2.0636 | 0.4975 |         0.632  | 2.7373 |    0.9363 |   14.1813 |
| B_Process              | Ridge        | 1554 | 5.3167 | 3.3311 | 0.0694 |         0.2945 | 3.1146 |    0.9595 |   23.1806 |
| C_Process_Comp         | XGBoost      | 1554 | 3.3685 | 1.7968 | 0.6265 |         0.7264 | 2.6506 |    0.9543 |   14.2134 |
| C_Process_Comp         | SingleTaskGP | 1554 | 3.4874 | 1.7697 | 0.5996 |         0.7249 | 2.6369 |    0.9408 |   12.8665 |
| C_Process_Comp         | RandomForest | 1554 | 3.5471 | 1.8244 | 0.5858 |         0.7424 | 2.7163 |    0.9582 |   16.6916 |
| C_Process_Comp         | Ridge        | 1554 | 5.1644 | 3.2229 | 0.122  |         0.3633 | 3.0933 |    0.9627 |   22.6172 |
| D_Process_Comp_Context | SingleTaskGP | 1554 | 2.2972 | 1.2022 | 0.8263 |         0.8421 | 2.1234 |    0.9402 |    8.3518 |
| D_Process_Comp_Context | XGBoost      | 1554 | 2.7476 | 1.4424 | 0.7515 |         0.812  | 2.4471 |    0.9472 |   11.5024 |
| D_Process_Comp_Context | RandomForest | 1554 | 2.9958 | 1.5078 | 0.7045 |         0.8074 | 2.5256 |    0.9517 |   12.8228 |
| D_Process_Comp_Context | Ridge        | 1554 | 4.8263 | 3.032  | 0.2332 |         0.4257 | 3.0021 |    0.9588 |   18.5332 |

### 3.2 Paired Wilcoxon Signed-Rank Tests (5-Fold CV Out-of-Fold Absolute Errors)

| model        | comparison                               |   n_pairs |   median_AE_tier1 |   median_AE_tier2 |   pct_improved |     p_value |
|:-------------|:-----------------------------------------|----------:|------------------:|------------------:|---------------:|------------:|
| Ridge        | A_VED_only vs B_Process                  |      1554 |            2.6313 |            2.5678 |           51.7 | 0.000861675 |
| Ridge        | B_Process vs C_Process_Comp              |      1554 |            2.5678 |            2.3122 |           53.7 | 3.33827e-05 |
| Ridge        | C_Process_Comp vs D_Process_Comp_Context |      1554 |            2.3122 |            2.1079 |           52.4 | 0.00059697  |
| RandomForest | A_VED_only vs B_Process                  |      1554 |            1.6085 |            0.8179 |           64.6 | 3.75475e-46 |
| RandomForest | B_Process vs C_Process_Comp              |      1554 |            0.8179 |            0.6956 |           61   | 1.96768e-19 |
| RandomForest | C_Process_Comp vs D_Process_Comp_Context |      1554 |            0.6956 |            0.5773 |           61.3 | 3.51042e-24 |
| XGBoost      | A_VED_only vs B_Process                  |      1554 |            1.7527 |            1.0189 |           67.3 | 2.55579e-49 |
| XGBoost      | B_Process vs C_Process_Comp              |      1554 |            1.0189 |            0.8309 |           59.5 | 1.73013e-19 |
| XGBoost      | C_Process_Comp vs D_Process_Comp_Context |      1554 |            0.8309 |            0.6136 |           63.2 | 3.52619e-27 |
| SingleTaskGP | A_VED_only vs B_Process                  |      1554 |            2.0597 |            0.9798 |           70.5 | 5.32413e-63 |
| SingleTaskGP | B_Process vs C_Process_Comp              |      1554 |            0.9798 |            0.8211 |           58.4 | 1.22933e-14 |
| SingleTaskGP | C_Process_Comp vs D_Process_Comp_Context |      1554 |            0.8211 |            0.5088 |           63.6 | 1.23444e-36 |

### 3.3 Inter-Study and Cross-Alloy Extrapolation Audit (Tier C, `fig08`)

| scheme      | model        |    n |   RMSE |    MAE |      R2 |   Spearman_rho |   NLPD |   PICP_95 |   MPIW_95 |
|:------------|:-------------|-----:|-------:|-------:|--------:|---------------:|-------:|----------:|----------:|
| group_study | SingleTaskGP | 1554 | 5.4794 | 3.3108 |  0.0116 |         0.3518 | 3.7017 |    0.8764 |   15.0078 |
| group_study | RandomForest | 1554 | 5.6167 | 3.2066 | -0.0386 |         0.3744 | 3.739  |    0.8571 |   13.4332 |
| group_study | XGBoost      | 1554 | 5.7863 | 3.3877 | -0.1022 |         0.3587 | 3.8878 |    0.8456 |   13.6705 |
| group_study | Ridge        | 1554 | 6.0687 | 3.8248 | -0.2125 |         0.192  | 3.5302 |    0.8977 |   16.8456 |
| loao        | RandomForest | 1554 | 5.4572 | 3.2169 |  0.0196 |         0.2512 | 3.3392 |    0.8938 |   16.7094 |
| loao        | XGBoost      | 1554 | 5.9667 | 3.6789 | -0.172  |         0.0935 | 3.6499 |    0.8488 |   14.9051 |
| loao        | SingleTaskGP | 1554 | 5.9791 | 4.0273 | -0.1769 |         0.2068 | 3.8385 |    0.908  |   20.9313 |
| loao        | Ridge        | 1554 | 8.4605 | 6.2137 | -1.3565 |         0.0212 | 4.1042 |    0.7632 |   20.3304 |

Tier D `group_study`: `SingleTaskGP` `R^2 = -0.4006` (`RMSE = 6.5227%`), `XGBoost` `R^2 = -0.0912` (`RMSE = 5.7573%`).

### 3.4 Mechanical Property Surrogates (Dovgyy v1.1, Tier C, 5-Fold CV)

| target   | model        |   n |     RMSE |      MAE |     R2 |   Spearman_rho |   NLPD |   PICP_95 |   MPIW_95 |
|:---------|:-------------|----:|---------:|---------:|-------:|---------------:|-------:|----------:|----------:|
| UTS_MPa  | Ridge        | 614 | 330.106  | 149.528  | 0.1926 |         0.8218 | 7.9892 |    0.956  |  789      |
| UTS_MPa  | RandomForest | 614 | 131.42   |  83.6668 | 0.872  |         0.9249 | 6.3383 |    0.9577 |  592.536  |
| UTS_MPa  | XGBoost      | 614 | 135.356  |  85.9067 | 0.8643 |         0.9236 | 6.3845 |    0.9511 |  593.808  |
| UTS_MPa  | SingleTaskGP | 614 | 136.694  |  94.9265 | 0.8616 |         0.9134 | 6.3327 |    0.9137 |  512.205  |
| YS_MPa   | Ridge        | 561 | 191.747  | 135.214  | 0.7006 |         0.8214 | 6.7589 |    0.9144 |  690.09   |
| YS_MPa   | RandomForest | 561 | 130.571  |  80.0102 | 0.8612 |         0.9309 | 6.4859 |    0.9323 |  533.762  |
| YS_MPa   | XGBoost      | 561 | 133.108  |  81.527  | 0.8557 |         0.927  | 6.5061 |    0.9287 |  557.91   |
| YS_MPa   | SingleTaskGP | 561 | 132.547  |  88.1606 | 0.8569 |         0.9258 | 6.2809 |    0.9394 |  480.097  |
| EL_pct   | Ridge        | 609 |  15.5763 |  10.4244 | 0.3228 |         0.6473 | 4.2945 |    0.9573 |   84.7475 |
| EL_pct   | RandomForest | 609 |   9.7095 |   6.4096 | 0.7369 |         0.8369 | 3.7287 |    0.9507 |   43.7698 |
| EL_pct   | XGBoost      | 609 |   9.8642 |   6.476  | 0.7284 |         0.832  | 3.7305 |    0.9589 |   44.1468 |
| EL_pct   | SingleTaskGP | 609 |   9.1306 |   6.0676 | 0.7673 |         0.8272 | 3.615  |    0.9195 |   34.7047 |

## 4. Logit-Bounded Constrained Bayesian Optimization

### 4.1 Top 5 In-Trust-Region Fe-Alloy Recommendations (Table 8, `fig09`)

| alloy   |   rank |   P_W |   v_mm_s |   h_mm |   l_mm |   VED_J_mm3 |   build_rate_mm3_s |   mu_RD_pct |   CI95_lo |   CI95_hi |   PoF_RD_ge_99 |   nn_norm_dist |   nn_exp_RD_pct |
|:--------|-------:|------:|---------:|-------:|-------:|------------:|-------------------:|------------:|----------:|----------:|---------------:|---------------:|----------------:|
| 316L    |      1 | 277   |   1529.4 | 0.1214 | 0.0364 |       41    |              6.755 |      99.674 |    98.202 |    99.942 |         0.9003 |         0.222  |           99.87 |
| 316L    |      2 | 342.6 |   1303.7 | 0.1211 | 0.0372 |       58.28 |              5.879 |      99.825 |    99.017 |    99.969 |         0.9761 |         0.2474 |           99.78 |
| 316L    |      3 | 285   |   1334.4 | 0.1103 | 0.0362 |       53.47 |              5.33  |      99.718 |    98.29  |    99.954 |         0.9152 |         0.2438 |           99.87 |
| 316L    |      4 | 349.5 |   1319.4 | 0.1157 | 0.0347 |       65.92 |              5.303 |      99.858 |    99.41  |    99.966 |         0.9964 |         0.1702 |           99.78 |
| 316L    |      5 | 280.5 |   1487.4 | 0.1173 | 0.0303 |       52.98 |              5.295 |      99.723 |    98.834 |    99.935 |         0.9599 |         0.0581 |           99.87 |
| 18Ni300 |      1 | 431.1 |   1260.5 | 0.1088 | 0.0645 |       48.72 |              8.849 |      99.681 |    98.239 |    99.943 |         0.9045 |         0.1323 |           99.7  |
| 18Ni300 |      2 | 415.8 |   1371.2 | 0.0997 | 0.0637 |       47.77 |              8.704 |      99.6   |    98.494 |    99.895 |         0.9119 |         0.0817 |           99.39 |
| 18Ni300 |      3 | 408.8 |   1284.8 | 0.1094 | 0.0614 |       47.37 |              8.63  |      99.734 |    98.345 |    99.958 |         0.9217 |         0.1535 |           99.7  |
| 18Ni300 |      4 | 402.3 |   1146.8 | 0.1168 | 0.063  |       47.69 |              8.436 |      99.803 |    98.784 |    99.968 |         0.9598 |         0.1975 |           99.7  |
| 18Ni300 |      5 | 386.6 |   1234.3 | 0.1047 | 0.061  |       49.08 |              7.879 |      99.777 |    98.617 |    99.965 |         0.9463 |         0.1319 |           99.7  |

All recommendations use a logit-transformed GP target (enforcing `RD in (0, 100)%`), epistemic latent posterior (`observation_noise=False`), and normalized Euclidean trust region (`nn_dist <= 0.25`).

### 4.2 Closed-Loop Retrospective Benchmark (Table 9, `fig10`, BoTorch `LogExpectedImprovement`)

| pool                   |   n_pool |   true_feasible_pct |   oracle_best_feasible | strategy            |   final_best_feas_median |   final_best_feas_iqr |   pct_of_oracle_median |   final_feas_rate_median_pct |
|:-----------------------|---------:|--------------------:|-----------------------:|:--------------------|-------------------------:|----------------------:|-----------------------:|-----------------------------:|
| 316L_BuildRate_RD>=99% |      349 |               24.64 |                   7.92 | Random              |                     6.48 |                  3.42 |                   81.8 |                         21.6 |
| 316L_BuildRate_RD>=99% |      349 |               24.64 |                   7.92 | Unconstrained_LogEI |                     7.92 |                  0    |                  100   |                         20.3 |
| 316L_BuildRate_RD>=99% |      349 |               24.64 |                   7.92 | Constrained_BO      |                     7.92 |                  0    |                  100   |                         24.3 |
| MultiAlloy_UTS_EL>=10% |      602 |               58.14 |                1640    | Random              |                  1378    |                202.25 |                   84   |                         52.7 |
| MultiAlloy_UTS_EL>=10% |      602 |               58.14 |                1640    | Unconstrained_LogEI |                  1392    |                245    |                   84.9 |                         59.5 |
| MultiAlloy_UTS_EL>=10% |      602 |               58.14 |                1640    | Constrained_BO      |                  1420    |                112    |                   86.6 |                         64.9 |

### 4.3 Multi-Objective Pareto Front (`UTS_MPa` vs. `EL_pct`, Table 10, `fig11`)

- `316L_Pool`: hypervolume ratio = `0.9917` (`99.17%`).
- `MultiAlloy_Pool`: hypervolume ratio = `0.6897` (`68.97%`).

## 5. Mechanistic Interpretability and Fe-Alloy Windows

### 5.1 SHAP vs. GP ARD Relevance (Table 12, `fig12`-`fig14`)

| feature    |   shap_mean_abs |   shap_norm_importance |   gp_lengthscale |   gp_ard_norm_importance |
|:-----------|----------------:|-----------------------:|-----------------:|-------------------------:|
| P_W        |     2.18943     |            0.402492    |        0.0764297 |              0.327894    |
| v_mm_s     |     1.23461     |            0.226962    |        0.0665674 |              0.376473    |
| h_mm       |     0.576685    |            0.106014    |        0.140663  |              0.178163    |
| l_mm       |     0.425219    |            0.0781696   |        0.960955  |              0.0260791   |
| r_bar      |     0.348989    |            0.0641559   |       66.364     |              0.000377627 |
| delta_r    |     0.177602    |            0.0326493   |       26.0004    |              0.000963864 |
| k_rom_W_mK |     0.172378    |            0.031689    |       21.3173    |              0.00117561  |
| VEC        |     0.132114    |            0.024287    |       44.5747    |              0.000562222 |
| dS_mix     |     0.0753576   |            0.0138533   |        0.446504  |              0.0561268   |
| delta_chi  |     0.0453021   |            0.00832806  |        0.826714  |              0.0303138   |
| T_m_rom    |     0.0452617   |            0.00832063  |       36.659     |              0.00068362  |
| chi_bar    |     0.0159782   |            0.00293733  |       60.9871    |              0.00041092  |
| M_bar      |     0.000768926 |            0.000141355 |       32.2758    |              0.000776459 |

Spearman rank agreement: `rho = 0.5879` (`p = 0.03459`). The four process variables carry `81.4%` of XGBoost SHAP attribution and `90.9%` of GP ARD inverse-lengthscale share.

### 5.2 Empirical Fe-Alloy Feasible Windows (Table 11, `fig15`)

| dataset         | alloy   | regime                |   n |   pct_of_alloy |   P_W_median |   v_mm_s_median |   h_mm_median |   l_mm_median |   VED_J_mm3_median |   build_rate_mm3_s_median |
|:----------------|:--------|:----------------------|----:|---------------:|-------------:|----------------:|--------------:|--------------:|-------------------:|--------------------------:|
| Barrionuevo2025 | 316L    | Feasible (RD>=99.0%)  |  86 |           24.6 |        200   |             700 |        0.0995 |          0.03 |            82.1759 |                      2.16 |
| Barrionuevo2025 | 316L    | Infeasible (RD<99.0%) | 263 |           75.4 |        150   |             800 |        0.08   |          0.03 |            78.125  |                      1.8  |
| Barrionuevo2025 | 18Ni300 | Feasible (RD>=99.0%)  | 154 |           52.7 |        250   |             792 |        0.11   |          0.04 |            70.404  |                      3.9  |
| Barrionuevo2025 | 18Ni300 | Infeasible (RD<99.0%) | 138 |           47.3 |        222.5 |             884 |        0.105  |          0.04 |            66.6667 |                      3.6  |
| Dovgyy2022_v1.1 | 316L    | Feasible (RD>=99.0%)  | 148 |           48.1 |        300   |            1000 |        0.105  |          0.05 |            83.3333 |                      3.84 |
| Dovgyy2022_v1.1 | 316L    | Infeasible (RD<99.0%) | 160 |           51.9 |        160   |             775 |        0.105  |          0.03 |            93.75   |                      2.56 |

## 6. Explicit Methodological Limitations

1. Nominal compositions instead of lot-specific ICP-OES/XRF powder chemistry or interstitial O/N/C pickup.
2. Rule-of-mixtures thermophysical proxies (`T_m_rom`, `k_rom_W_mK`) omit mixing enthalpies, latent heat, and absorptivity; GP ARD assigns large lengthscales (`21-66`) to several collinear nominal descriptors.
3. Large inter-laboratory shifts constrain `GroupKFold`/`LOAO` point extrapolation (`R^2 <= 0.0196` Tier C).
4. Split-conformal constant intervals are mapped to `sigma_eq = q_hat / 1.96` strictly as a Gaussian-equivalent approximation for unified NLPD comparison.
5. Public source tables lack EBSD texture, magnetic hysteresis/saturation, and residual-stress labels.

## 7. Automated Verification

Test results (`pytest -v`) saved to `outputs/reports/pytest_results.txt`. All 6 tests passed with exit code `0`.
