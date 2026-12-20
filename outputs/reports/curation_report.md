# Data Curation and Physics-Informed Featurization Report

## 1. Row-Filtering and Cleaning Audit Log

| Dataset | Step | Rows Before | Rows After | Dropped | Details |
|---|---|---:|---:|---:|---|
| `barrionuevo_2025` | `raw_load` | 1579 | 1579 | 0 | Loaded sheet 'data' |
| `barrionuevo_2025` | `physical_bounds_filter` | 1579 | 1554 | 25 | Require P_W, v_mm_s, h_mm > 0, l_mm in (0, 0.10] mm (standard LPBF <= 100 um), and RD_pct in (0, 100] |
| `barrionuevo_2025` | `duplicate_audit` | 1554 | 1554 | 0 | Exact (alloy, P, v, h, l, RD, study_id) duplicates retained for provenance: 12 |
| `dovgyy_2022` | `raw_load` | 2187 | 2187 | 0 | Loaded sheet 'Sheet1' (2-row header, data_only=True) |
| `dovgyy_2022` | `ffill_merged_study_links` | 2187 | 2187 | 0 | Forward-filled 403 merged 'Link to paper' cells within identical contiguous author blocks |
| `dovgyy_2022` | `repair_double_dot_typos` | 2187 | 2187 | 0 | Repaired 3 double-dot decimal typos in 'Density/Consolidation (%)' (e.g., '99..93' -> 99.93) |
| `dovgyy_2022` | `rd_physical_bounds_to_nan` | 2187 | 2187 | 0 | Coerced 1 physically invalid RD_pct entries (<=0 or >100%) to NaN |
| `dovgyy_2022` | `valid_process_parameters_filter` | 2187 | 1776 | 411 | Require non-null, strictly positive (P_W, v_mm_s, h_mm) and l_mm in (0, 0.10] mm |
| `dovgyy_2022` | `require_any_target` | 1776 | 1753 | 23 | Require at least one non-null property among ['RD_pct', 'hardness_HV', 'YS_MPa', 'UTS_MPa', 'EL_pct', 'E_GPa', 'fatigue_life_cycles'] |

## 2. Curated Dataset Dimensions

- **Barrionuevo et al. (2025) density dataset (`featurized_density.parquet`)**: `n = 1554` rows, `6` alloys, `83` unique studies.
- **Dovgyy et al. (v1.1) mechanical dataset (`featurized_mechanical.parquet`)**: `n = 1753` rows, `17` alloys, `205` unique studies.

### Non-null Target Coverage in Dovgyy et al. (v1.1) Curated Table

| Target | Non-null n | Min | Median | Max |
|---|---:|---:|---:|---:|
| `RD_pct` | 1420 | 35.9 | 99 | 100 |
| `hardness_HV` | 356 | 116 | 314 | 1.28e+03 |
| `YS_MPa` | 561 | 12 | 620 | 1.72e+03 |
| `UTS_MPa` | 614 | 14 | 876 | 1.72e+03 |
| `EL_pct` | 609 | 0.8 | 14.9 | 100 |
| `E_GPa` | 154 | 0.54 | 113 | 214 |
| `fatigue_life_cycles` | 199 | 2.21e+03 | 2.38e+05 | 5.04e+07 |

## 3. Physics-Informed Composition Descriptors (Verified Conservation)

| Alloy | Class | wt.sum | at.sum | r_bar [A] | delta_r [%] | VEC | chi_bar | dS_mix [J/mol/K] | T_m_rom [K] | k_rom [W/m/K] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `AlSi10Mg` | Al-based alloy | 1.000000 | 1.000000 | 1.398 | 7.06 | 3.11 | 1.637 | 3.05 | 1009 | 227.6 |
| `Fe54.35Cr18.47Mn2.05Mo13.93W5.77B3.22C0.90Si1.32` | BMG | 1.000000 | 1.000000 | 1.269 | 8.59 | 6.97 | 1.884 | 11.41 | 2167 | 94.4 |
| `Pd43Ni10Cu27P20` | BMG | 1.000000 | 1.000000 | 1.259 | 10.91 | 9.27 | 2.088 | 10.55 | 1389 | 148.3 |
| `Zr52.5Cu17.9Ni14.6Al10Ti5` | BMG | 1.000000 | 1.000000 | 1.467 | 10.39 | 6.03 | 1.555 | 10.87 | 1803 | 121.7 |
| `CuCrZr` | Cu-based alloy | 1.000000 | 1.000000 | 1.280 | 0.72 | 10.95 | 1.897 | 0.50 | 1366 | 397.8 |
| `316L` | Fe-based austenitic steel | 1.000000 | 1.000000 | 1.258 | 3.79 | 7.76 | 1.815 | 9.00 | 1871 | 86.2 |
| `18Ni300` | Fe-based maraging steel | 1.000000 | 1.000000 | 1.261 | 2.36 | 8.36 | 1.856 | 7.57 | 1824 | 85.2 |
| `Al0.3CoCrFeNi` | HEA | 1.000000 | 1.000000 | 1.270 | 3.64 | 7.88 | 1.805 | 12.83 | 1806 | 101.5 |
| `Al0.5Cr0.9FeNi2.5V0.2` | HEA | 1.000000 | 1.000000 | 1.274 | 4.42 | 8.02 | 1.810 | 11.06 | 1764 | 101.3 |
| `Al0.5FeCoCrNi` | HEA | 1.000000 | 1.000000 | 1.277 | 4.38 | 7.67 | 1.797 | 13.15 | 1767 | 107.5 |
| `AlCoCrFeNi` | HEA | 1.000000 | 1.000000 | 1.292 | 5.44 | 7.20 | 1.778 | 13.38 | 1684 | 120.4 |
| `Co1.5CrFeNi1.5Ti0.5Mo0.1` | HEA | 1.000000 | 1.000000 | 1.277 | 5.06 | 8.05 | 1.814 | 13.37 | 1874 | 86.7 |
| `CoCrFeNi` | HEA | 1.000000 | 1.000000 | 1.258 | 1.18 | 8.25 | 1.820 | 11.53 | 1872 | 91.3 |
| `CoCrFeNiMn` | HEA | 1.000000 | 1.000000 | 1.260 | 1.12 | 8.00 | 1.766 | 13.38 | 1801 | 74.6 |
| `Ni6Cr4WFe9Ti` | HEA | 1.000000 | 1.000000 | 1.274 | 4.22 | 7.90 | 1.832 | 11.03 | 1953 | 87.6 |
| `Hastelloy X` | Ni-based superalloy | 1.000000 | 1.000000 | 1.261 | 3.08 | 8.30 | 1.845 | 11.03 | 1923 | 92.6 |
| `IN625` | Ni-based superalloy | 1.000000 | 1.000000 | 1.265 | 3.99 | 8.52 | 1.849 | 9.30 | 1929 | 93.4 |
| `IN718` | Ni-based superalloy | 1.000000 | 1.000000 | 1.267 | 4.05 | 8.39 | 1.829 | 10.74 | 1888 | 90.1 |
| `Ti6Al4V` | Ti-based alloy | 1.000000 | 1.000000 | 1.461 | 1.80 | 3.93 | 1.550 | 3.99 | 1847 | 44.1 |

## 4. Methodological Caveat

All composition descriptors are computed from literature-verified nominal specifications or nominal molar stoichiometries 
rather than lot-specific ICP-OES/XRF powder chemistry measurements. Rule-of-mixtures proxies (`T_m_rom`, `k_rom_W_mK`) 
omit liquid-phase mixing enthalpies, latent heats, and temperature-dependent laser absorptivity.
