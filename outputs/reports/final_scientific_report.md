# Final Scientific Report: `am-opt-steels`

**Uncertainty-Aware Process-Composition Optimization Framework for Laser Additive Manufacturing of Specialty Steels**

## 1. Data Provenance and Integrity

Two independent, publicly archived empirical LPBF workbooks were ingested read-only without fabricating, synthesizing, or artificially merging rows across sources:

1. **Barrionuevo et al. (2025)** - DOI: `10.7910/DVN/VPBQK8` (`data/raw/dataset.xlsx`, SHA-256: `de80f4a0acdbf3c88ec1d2092145c1430df7370a716fe2df9f85cb4cf71ba32d`).
   - Curated table: `data/processed/featurized_density.parquet` (`n = 1579`, `6` alloys, `85` normalized DOI studies).
2. **Dovgyy et al. (v1.1)** - DOI: `10.5281/zenodo.6514897` (`data/raw/Process_Parameters_and_Properties_LPBF_v1.1.xlsx`, SHA-256: `75ac50ee98ce42dc9ab046cc27dd971b56919a732d221493b77c197005a20d00`).
   - Raw rows loaded: `2187` (`17` unique material labels). Curated table requiring strictly positive `(P_W, v_mm_s, h_mm, l_mm)` and at least one valid target: `data/processed/featurized_mechanical.parquet` (`n = 1769`, `17` canonical alloys).
   - Non-null targets in curated mechanical table: `RD_pct` (`1436`), `hardness_HV` (`356`), `YS_MPa` (`562`), `UTS_MPa` (`615`), `EL_pct` (`610`), `E_GPa` (`154`), `fatigue_life_cycles` (`199`).

All 19 mapped alloys passed atomic-fraction and mass-fraction conservation checks (`wt_frac_sum = 1.0`, `at_frac_sum = 1.0`) via `pymatgen`.

## 2. Empirical Proof of the Volumetric Energy-Density Trap

Within narrow `+/-5%` nominal VED bins containing at least 3 measurements of the same alloy (Table 2, `fig02`, `fig03`):

| alloy    |   n_total |   n_bins_ge_3 |   median_bin_RD_range_pct |   max_bin_RD_range_pct |   pct_bins_range_gt_2pct |   n_within_study_iso_ved_pairs |   max_within_study_delta_RD_pct |   spearman_VED_RD |
|:---------|----------:|--------------:|--------------------------:|-----------------------:|-------------------------:|-------------------------------:|--------------------------------:|------------------:|
| 316L     |       358 |            20 |                     10.81 |                  33.66 |                     95   |                            448 |                           17.6  |             0.235 |
| AlSi10Mg |       353 |            27 |                      9.2  |                  25.5  |                     92.6 |                            377 |                           10.6  |            -0.002 |
| 18Ni300  |       292 |            16 |                      7.33 |                  16.76 |                     93.8 |                            349 |                           11.6  |             0.176 |
| IN718    |       241 |            18 |                      3.51 |                  10.7  |                     83.3 |                            393 |                            5.09 |             0.368 |
| Ti6Al4V  |       197 |            19 |                      9.88 |                  46.1  |                     94.7 |                            104 |                            4.45 |             0.019 |
| CuCrZr   |       138 |            19 |                      6.28 |                  17.5  |                     84.2 |                             90 |                            6.28 |            -0.013 |

A total of `109` extreme iso-VED matched pairs (`Delta RD >= 1.0%`) were logged in `outputs/tables/table3_iso_ved_matched_pairs.csv`. In `316L`, identical nominal VED (`52.08 J/mm^3` vs. `52.08 J/mm^3`) produced divergent outcomes of `66.18%` and `99.84%` relative density (`Delta RD = 33.66%`). Even strictly within the same publication, `316L` exhibits `448` iso-VED pairs with a maximum spread of `17.60%` RD.

## 3. Surrogate Benchmarking and Uncertainty Quantification

### 3.1 Five-Fold Cross-Validation Density Ablation (Table 4, `fig05`–`fig07`)

| tier                   | model        |    n |   RMSE |    MAE |     R2 |   Spearman_rho |   NLPD |   PICP_95 |   MPIW_95 |
|:-----------------------|:-------------|-----:|-------:|-------:|-------:|---------------:|-------:|----------:|----------:|
| A_VED_only             | SingleTaskGP | 1579 | 4.9403 | 3.1    | 0.1878 |         0.2226 | 3.0265 |    0.9455 |   20.2177 |
| A_VED_only             | XGBoost      | 1579 | 5.0813 | 3.0221 | 0.1408 |         0.3124 | 3.0549 |    0.9481 |   20.6546 |
| A_VED_only             | RandomForest | 1579 | 5.319  | 2.9938 | 0.0586 |         0.3659 | 3.107  |    0.9614 |   24.0524 |
| A_VED_only             | Ridge        | 1579 | 5.4759 | 3.4077 | 0.0022 |         0.03   | 3.2346 |    0.9493 |   21.8501 |
| B_Process              | RandomForest | 1579 | 3.8145 | 1.8555 | 0.5158 |         0.735  | 2.806  |    0.9449 |   14.1495 |
| B_Process              | XGBoost      | 1579 | 3.861  | 2.0254 | 0.5039 |         0.6811 | 2.8095 |    0.9449 |   14.5021 |
| B_Process              | SingleTaskGP | 1579 | 4.138  | 2.2975 | 0.4302 |         0.5581 | 2.8029 |    0.9373 |   15.0371 |
| B_Process              | Ridge        | 1579 | 5.274  | 3.28   | 0.0744 |         0.2919 | 3.2756 |    0.9462 |   20.7526 |
| C_Process_Comp         | RandomForest | 1579 | 3.5435 | 1.7075 | 0.5822 |         0.784  | 2.6964 |    0.9455 |   13.8554 |
| C_Process_Comp         | XGBoost      | 1579 | 3.6002 | 1.8034 | 0.5687 |         0.7444 | 2.7171 |    0.95   |   14.1902 |
| C_Process_Comp         | SingleTaskGP | 1579 | 3.8615 | 2.0801 | 0.5038 |         0.6397 | 2.7557 |    0.9474 |   14.5396 |
| C_Process_Comp         | Ridge        | 1579 | 5.1645 | 3.1717 | 0.1124 |         0.3493 | 3.2036 |    0.9538 |   20.446  |
| D_Process_Comp_Context | XGBoost      | 1579 | 2.723  | 1.3788 | 0.7533 |         0.822  | 2.4692 |    0.9506 |   11.5862 |
| D_Process_Comp_Context | RandomForest | 1579 | 2.9435 | 1.3973 | 0.7117 |         0.8315 | 2.5509 |    0.9468 |   10.8425 |
| D_Process_Comp_Context | SingleTaskGP | 1579 | 3.3121 | 1.6877 | 0.635  |         0.7247 | 2.4708 |    0.9291 |   10.3916 |
| D_Process_Comp_Context | Ridge        | 1579 | 4.821  | 3.0236 | 0.2266 |         0.4023 | 3.0168 |    0.9525 |   18.0328 |

### 3.2 Paired Wilcoxon Signed-Rank Tests on Out-of-Fold Absolute Errors (Table 6)

| model        | comparison                               |   n_pairs |   median_AE_tier1 |   median_AE_tier2 |   pct_improved |     p_value |
|:-------------|:-----------------------------------------|----------:|------------------:|------------------:|---------------:|------------:|
| Ridge        | A_VED_only vs B_Process                  |      1579 |            2.6054 |            2.5221 |           52.8 | 0.00013818  |
| Ridge        | B_Process vs C_Process_Comp              |      1579 |            2.5221 |            2.316  |           48.1 | 1.02018e-05 |
| Ridge        | C_Process_Comp vs D_Process_Comp_Context |      1579 |            2.316  |            2.0818 |           51   | 0.014543    |
| RandomForest | A_VED_only vs B_Process                  |      1579 |            1.6034 |            0.7361 |           66.3 | 9.70186e-56 |
| RandomForest | B_Process vs C_Process_Comp              |      1579 |            0.7361 |            0.6408 |           58.3 | 2.50166e-16 |
| RandomForest | C_Process_Comp vs D_Process_Comp_Context |      1579 |            0.6408 |            0.5423 |           59.7 | 2.49454e-17 |
| XGBoost      | A_VED_only vs B_Process                  |      1579 |            1.7348 |            0.9632 |           67.8 | 1.51093e-52 |
| XGBoost      | B_Process vs C_Process_Comp              |      1579 |            0.9632 |            0.7752 |           61.2 | 5.42959e-23 |
| XGBoost      | C_Process_Comp vs D_Process_Comp_Context |      1579 |            0.7752 |            0.5906 |           62.3 | 3.36142e-34 |
| SingleTaskGP | A_VED_only vs B_Process                  |      1579 |            2.1128 |            1.1412 |           66.9 | 6.22704e-42 |
| SingleTaskGP | B_Process vs C_Process_Comp              |      1579 |            1.1412 |            0.9718 |           58.3 | 4.93508e-11 |
| SingleTaskGP | C_Process_Comp vs D_Process_Comp_Context |      1579 |            0.9718 |            0.7371 |           59   | 1.64022e-18 |

### 3.3 Inter-Study and Cross-Alloy Extrapolation Audit (Table 5, Tier C, `fig08`)

| scheme      | model        |    n |   RMSE |    MAE |      R2 |   Spearman_rho |   NLPD |   PICP_95 |   MPIW_95 |
|:------------|:-------------|-----:|-------:|-------:|--------:|---------------:|-------:|----------:|----------:|
| group_study | RandomForest | 1579 | 5.3923 | 3.0259 |  0.0324 |         0.4045 | 3.6569 |    0.8803 |   14.3827 |
| group_study | Ridge        | 1579 | 5.6164 | 3.4446 | -0.0496 |         0.216  | 3.1884 |    0.9443 |   21.2213 |
| group_study | SingleTaskGP | 1579 | 5.6215 | 3.2802 | -0.0516 |         0.3007 | 3.4362 |    0.9006 |   16.8083 |
| group_study | XGBoost      | 1579 | 5.6558 | 3.2048 | -0.0644 |         0.3575 | 3.9814 |    0.8714 |   14.1539 |
| loao        | RandomForest | 1579 | 5.4848 | 3.2216 | -0.001  |         0.231  | 3.3359 |    0.8835 |   15.6946 |
| loao        | SingleTaskGP | 1579 | 5.8111 | 3.5659 | -0.1237 |         0.1318 | 3.5488 |    0.9139 |   20.3224 |
| loao        | XGBoost      | 1579 | 5.8431 | 3.5582 | -0.1361 |         0.1151 | 3.6561 |    0.841  |   13.5755 |
| loao        | Ridge        | 1579 | 8.2255 | 5.9666 | -1.2514 |         0.0506 | 3.7148 |    0.8144 |   20.8601 |

### 3.4 Mechanical Property Surrogates on Dovgyy et al. v1.1 (Table 7, Tier C, 5-Fold CV)

| target   | model        |   n |     RMSE |      MAE |      R2 |   Spearman_rho |   NLPD |   PICP_95 |   MPIW_95 |
|:---------|:-------------|----:|---------:|---------:|--------:|---------------:|-------:|----------:|----------:|
| UTS_MPa  | Ridge        | 615 | 229.291  | 155.09   |  0.6103 |         0.8011 | 6.8595 |    0.9496 |  952.48   |
| UTS_MPa  | RandomForest | 615 | 124.903  |  79.208  |  0.8843 |         0.9335 | 6.2596 |    0.935  |  505.615  |
| UTS_MPa  | XGBoost      | 615 | 125.69   |  79.256  |  0.8829 |         0.9341 | 6.2616 |    0.935  |  498.257  |
| UTS_MPa  | SingleTaskGP | 615 | 137.594  |  95.4785 |  0.8597 |         0.9111 | 6.3274 |    0.9203 |  511.62   |
| YS_MPa   | Ridge        | 562 | 389.821  | 150.888  | -0.2374 |         0.8364 | 9.8086 |    0.9342 |  788.473  |
| YS_MPa   | RandomForest | 562 | 125.279  |  78.2517 |  0.8722 |         0.9338 | 6.3916 |    0.9555 |  616.435  |
| YS_MPa   | XGBoost      | 562 | 129.805  |  79.3704 |  0.8628 |         0.9285 | 6.4482 |    0.9466 |  606.277  |
| YS_MPa   | SingleTaskGP | 562 | 134.697  |  87.612  |  0.8523 |         0.9255 | 6.2882 |    0.9359 |  474.433  |
| EL_pct   | Ridge        | 610 |  15.6443 |  10.4058 |  0.3164 |         0.6482 | 4.2939 |    0.9656 |   85.4298 |
| EL_pct   | RandomForest | 610 |   8.4178 |   5.7276 |  0.8021 |         0.8542 | 3.6267 |    0.9738 |   43.8013 |
| EL_pct   | XGBoost      | 610 |   8.5379 |   5.7391 |  0.7964 |         0.8489 | 3.6381 |    0.9754 |   44.4369 |
| EL_pct   | SingleTaskGP | 610 |   8.8056 |   5.9088 |  0.7834 |         0.8323 | 3.5862 |    0.9295 |   34.6598 |

**Key Finding:** Disaggregating VED into `(P_W, v_mm_s, h_mm, l_mm)` gives statistically significant error reductions across all four model families (`p = 9.70e-56` for RandomForest, `p = 1.51e-52` for XGBoost, `p = 6.23e-42` for SingleTaskGP). Adding nominal composition descriptors (Tier C) and process/measurement context (Tier D) gives further statistically significant improvements (`XGBoost` Tier D `R^2 = 0.7533`, `RMSE = 2.7230%`, `PICP_95 = 0.9506`). However, under strict `GroupKFold` by study and `Leave-One-Alloy-Out (LOAO)`, `R^2` drops near zero (`-0.0010` to `0.0324`), indicating large inter-laboratory offset and limited extrapolation across only six chemically distinct alloys without alloy-specific calibration. Under distribution shift, `SingleTaskGP` preserves better uncertainty coverage (`PICP_95 = 0.9006` GroupKFold; `0.9139` LOAO) than split-conformal XGBoost (`0.8714` / `0.8410`).

## 4. Constrained Bayesian Optimization and Pareto Front Discovery

### 4.1 Closed-Loop Retrospective Benchmark (Table 9, `fig10`)

| pool                   |   n_pool |   true_feasible_pct |   oracle_best_feasible | strategy             |   final_best_feas_median |   final_best_feas_iqr |   pct_of_oracle_median |   final_feas_rate_median_pct |
|:-----------------------|---------:|--------------------:|-----------------------:|:---------------------|-------------------------:|----------------------:|-----------------------:|-----------------------------:|
| 316L_BuildRate_RD>=99% |      358 |               24.86 |                   7.92 | Random               |                     4.68 |                  2.7  |                   59.1 |                         24.3 |
| 316L_BuildRate_RD>=99% |      358 |               24.86 |                   7.92 | Unconstrained_qLogEI |                     7.92 |                  0    |                  100   |                         27   |
| 316L_BuildRate_RD>=99% |      358 |               24.86 |                   7.92 | Constrained_BO       |                     7.92 |                  0    |                  100   |                         39.2 |
| MultiAlloy_UTS_EL>=10% |      603 |               58.04 |                1640    | Random               |                  1378    |                215.5  |                   84   |                         55.4 |
| MultiAlloy_UTS_EL>=10% |      603 |               58.04 |                1640    | Unconstrained_qLogEI |                  1225    |                312.75 |                   74.7 |                         48.6 |
| MultiAlloy_UTS_EL>=10% |      603 |               58.04 |                1640    | Constrained_BO       |                  1350.5  |                283.5  |                   82.3 |                         48.6 |

On the `316L` density pool (`n = 358`, `24.86%` feasible, oracle build rate `7.92 mm^3/s`), `Constrained_BO` matched the oracle build rate (`7.92 mm^3/s`, IQR `0.00`) while increasing cumulative feasibility rate to **`39.2%`**, compared to `27.0%` for unconstrained `qLogEI` and `24.3%` for random sampling.

### 4.2 Continuous CBO Observations and Boundary Caveat (Table 8, `fig09`)

- **`18Ni300` (`n = 292`)**: `10 / 12000` Sobol candidates strictly met `P(RD >= 99.0%) >= 0.90`. Top build: `P = 126.2 W`, `v = 791.6 mm/s`, `h = 0.0888 mm`, `l = 0.0399 mm`, build rate `2.804 mm^3/s`, `PoF = 0.9490`, nearest-neighbor empirical `RD = 100.00%`. Note that the unbounded Gaussian GP posterior mean reaches `101.66%` (`> 100%`), motivating logit/Beta-bounded likelihoods in future work.
- **`316L` (`n = 358`)**: `0 / 12000` Sobol candidates met `P(RD >= 99.0%) >= 0.90` under the full multi-study noise floor (`sigma_RD = 5.017%` prior reversion in sparse high-layer-thickness corners `l_mm ~ 0.34 mm`). This shows that multi-study epistemic/aleatoric noise prevents certified `90%` feasibility without bounding `l_mm` to thin-layer regimes or calibrating to a single machine.

### 4.3 Multi-Objective Pareto Optimization (`UTS_MPa` vs. `EL_pct`, Table 10, `fig11`)

- `316L_Pool`: Final discovered hypervolume ratio = `0.9941` (`99.41%` of true pool Pareto hypervolume).
- `MultiAlloy_Pool`: Final discovered hypervolume ratio = `0.6765` (`67.65%` of true pool Pareto hypervolume).

## 5. Mechanistic Interpretability and Fe-Alloy Feasible Windows

### 5.1 XGBoost SHAP vs. GP ARD Inverse Lengthscales (Table 12, `fig12`–`fig14`)

| feature    |   shap_mean_abs |   shap_norm_importance |   gp_lengthscale |   gp_ard_norm_importance |
|:-----------|----------------:|-----------------------:|-----------------:|-------------------------:|
| P_W        |      2.13677    |            0.395261    |        0.123395  |              0.193403    |
| v_mm_s     |      1.30556    |            0.241504    |        0.106347  |              0.224407    |
| h_mm       |      0.546801   |            0.101148    |        0.0607523 |              0.392825    |
| l_mm       |      0.355937   |            0.0658414   |        0.206524  |              0.115555    |
| r_bar      |      0.318722   |            0.0589574   |      293.543     |              8.13e-05    |
| delta_r    |      0.199223   |            0.0368524   |      321.936     |              7.41296e-05 |
| dS_mix     |      0.175757   |            0.0325115   |        0.522518  |              0.0456731   |
| VEC        |      0.123038   |            0.0227597   |      401.11      |              5.94975e-05 |
| k_rom_W_mK |      0.116302   |            0.0215136   |      216.133     |              0.000110418 |
| T_m_rom    |      0.0576653  |            0.010667    |      397.99      |              5.99639e-05 |
| delta_chi  |      0.0443941  |            0.00821204  |        0.87746   |              0.0271978   |
| chi_bar    |      0.0220965  |            0.00408742  |      390.534     |              6.11087e-05 |
| M_bar      |      0.00370447 |            0.000685254 |       48.5171    |              0.000491889 |

Global importance rankings agree significantly between tree-based SHAP and kernel-based GP ARD (`Spearman rho = 0.6264`, `p = 0.0220`). The four disaggregated process variables account for `80.4%` of total XGBoost SHAP attribution and `92.6%` of GP ARD inverse-lengthscale share.

### 5.2 Empirical Fe-Alloy Feasible Windows (`RD >= 99.0%`, Table 11, `fig15`)

| dataset         | alloy   | regime                |   n |   pct_of_alloy |   P_W_median |   v_mm_s_median |   h_mm_median |   l_mm_median |   VED_J_mm3_median |   build_rate_mm3_s_median |
|:----------------|:--------|:----------------------|----:|---------------:|-------------:|----------------:|--------------:|--------------:|-------------------:|--------------------------:|
| Barrionuevo2025 | 316L    | Feasible (RD>=99.0%)  |  89 |           24.9 |        200   |             700 |         0.099 |          0.03 |            83.3333 |                      2.16 |
| Barrionuevo2025 | 316L    | Infeasible (RD<99.0%) | 269 |           75.1 |        150   |             800 |         0.08  |          0.03 |            79.3651 |                      1.8  |
| Barrionuevo2025 | 18Ni300 | Feasible (RD>=99.0%)  | 154 |           52.7 |        250   |             792 |         0.11  |          0.04 |            70.404  |                      3.9  |
| Barrionuevo2025 | 18Ni300 | Infeasible (RD<99.0%) | 138 |           47.3 |        222.5 |             884 |         0.105 |          0.04 |            66.6667 |                      3.6  |
| Dovgyy2022_v1.1 | 316L    | Feasible (RD>=99.0%)  | 148 |           48.1 |        300   |            1000 |         0.105 |          0.05 |            83.3333 |                      3.84 |
| Dovgyy2022_v1.1 | 316L    | Infeasible (RD<99.0%) | 160 |           51.9 |        160   |             775 |         0.105 |          0.03 |            93.75   |                      2.56 |

## 6. Explicit Methodological Limitations

1. **Nominal compositions:** Descriptors use ASTM/ASM/EOS nominal specifications or stoichiometric formulas rather than lot-specific ICP-OES/XRF powder chemistry or interstitial pickup (O, N, C).
2. **Rule-of-mixtures proxies:** `T_m_rom` and `k_rom_W_mK` omit liquid-phase enthalpies of mixing, latent heat, temperature-dependent thermal conductivity, and laser absorptivity.
3. **Inter-laboratory confounding:** Large study-to-study variance (machine calibration, beam quality, gas flow, density protocol) limits `GroupKFold` and `LOAO` point accuracy (`R^2 <= 0.032`).
4. **Gaussian posterior bounds:** Standard `SingleTaskGP` likelihoods do not enforce the physical upper bound `RD <= 100%` (observed on `18Ni300` where `mu_RD` reaches `101.7%`).
5. **Absent microstructural/functional labels:** Public source tables contain no EBSD texture, grain-size distributions, soft/hard magnetic properties, or residual-stress measurements.

## 7. Automated Verification

Test suite (`pytest -v`) saved to `outputs/reports/pytest_results.txt`. All unit and integration tests passed with exit code `0`.
