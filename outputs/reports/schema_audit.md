# Raw Data Schema Audit Report

Generated (UTC): `2026-12-20T14:06:10.006662+00:00`

## 1. File Integrity (SHA-256)

| Dataset | Filename | Size (bytes) | SHA-256 | Sheets | Rows | Cols |
|---|---|---:|---|---|---:|---:|
| barrionuevo_2025 | `dataset.xlsx` | 221,891 | `de80f4a0acdbf3c88ec1d2092145c1430df7370a716fe2df9f85cb4cf71ba32d` | data, Cluster 1, Cluster 2, Cluster 3, Cluster 4, resumen | 1,579 | 15 |
| dovgyy_2022 | `Process_Parameters_and_Properties_LPBF_v1.1.xlsx` | 515,213 | `75ac50ee98ce42dc9ab046cc27dd971b56919a732d221493b77c197005a20d00` | Sheet1 | 2,187 | 48 |

## 2. Workbook: `dataset.xlsx` (barrionuevo_2025)

### Material Label Counts

| Raw Material Label | Count |
|---|---:|
| `316L` | 358 |
| `AlSi10Mg` | 353 |
| `18Ni300` | 292 |
| `IN718` | 241 |
| `Ti6Al4V` | 197 |
| `CuCrZr` | 138 |

Unique non-null DOI strings: **85**

### Column Audit

| Column | Dtype | Non-null | Missing (%) | Numeric | Non-numeric str | Unique | Min | Median | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `No.` | int64 | 1579 | 0.00 | 1579 | 0 | 1579 | 1 | 790 | 1579 |
| `Material` | object | 1579 | 0.00 | 0 | 1579 | 6 | - | - | - |
| `Density Measurement Method` | object | 1579 | 0.00 | 0 | 1579 | 3 | - | - | - |
| `Atmosphere` | object | 1579 | 0.00 | 0 | 1579 | 3 | - | - | - |
| `Printed Geom.` | object | 1579 | 0.00 | 0 | 1579 | 5 | - | - | - |
| `Laser Power (W)` | float64 | 1579 | 0.00 | 1579 | 0 | 82 | 30 | 200 | 950 |
| `Scan Speed (mm/s)` | float64 | 1579 | 0.00 | 1579 | 0 | 170 | 18.76 | 800 | 1e+04 |
| `Hatch space (mm)` | float64 | 1579 | 0.00 | 1579 | 0 | 106 | 0.018 | 0.1 | 0.8 |
| `Layer thickness (mm)` | float64 | 1579 | 0.00 | 1579 | 0 | 21 | 0.02 | 0.03 | 0.46 |
| `Spot size (mm)` | float64 | 1579 | 0.00 | 1579 | 0 | 22 | 0.025 | 0.08 | 0.4 |
| `Geometric Factor` | float64 | 1579 | 0.00 | 1579 | 0 | 85 | 0.9996 | 25 | 89.99 |
| `D50 μm` | float64 | 1579 | 0.00 | 1579 | 0 | 61 | 14.63 | 31.06 | 68 |
| `RD (%)` | float64 | 1579 | 0.00 | 1579 | 0 | 1054 | 34.84 | 98.21 | 100 |
| `Printer Model` | object | 1579 | 0.00 | 0 | 1579 | 51 | - | - | - |
| `DOI` | object | 1579 | 0.00 | 0 | 1579 | 86 | - | - | - |

## 2. Workbook: `Process_Parameters_and_Properties_LPBF_v1.1.xlsx` (dovgyy_2022)

### Material Label Counts

| Raw Material Label | Count |
|---|---:|
| `TI6Al4V` | 697 |
| `IN718` | 320 |
| `316L` | 317 |
| `AlSi10Mg` | 311 |
| `Hastelloy X` | 185 |
| `IN625` | 157 |
| `CoCrFeNiMn` | 84 |
| `Zr_{52.5}Cu_{17.9}Ni_{14.6}Al_{10}Ti_{5}` | 48 |
| `CoCrFeNi` | 36 |
| `Pd_{43}Ni_{10}Cu_{27}P_{20} ` | 12 |
| `AlCoCrFeNi` | 8 |
| `Co1.5CrFeNi1.5Ti0.5Mo0.1` | 3 |
| `Al0.3CoCrFeNi` | 2 |
| ` Al0.5Cr0.9FeNi2.5V0.2` | 2 |
| `Al0.5FeCoCrNi` | 2 |
| `Fe_{54.35}Cr_{18.47}Mn_{2.05}Mo_{13.93}W_{5.77}B_{3.22}C_{0.90}Si_{1.32} ` | 2 |
| `Ni6Cr4WFe9Ti` | 1 |

Non-numeric density tokens detected: `['99..63', '99..93', 'N/A']`
Merged cell ranges count: **39**

### Column Audit

| Column | Dtype | Non-null | Missing (%) | Numeric | Non-numeric str | Unique | Min | Median | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Material :: Material` | object | 2187 | 0.00 | 0 | 2187 | 17 | - | - | - |
| `Paper :: Author's last name` | object | 2187 | 0.00 | 0 | 2187 | 140 | - | - | - |
| `Paper :: Year` | float64 | 2181 | 0.27 | 2181 | 0 | 16 | 2007 | 2018 | 2024 |
| `Paper :: Link to paper` | object | 1781 | 18.56 | 0 | 1781 | 268 | - | - | - |
| `Printer used :: Manufacturer` | object | 2084 | 4.71 | 0 | 2084 | 34 | - | - | - |
| `Printer used :: Model` | object | 1905 | 12.89 | 32 | 1873 | 69 | 500 | 500 | 500 |
| `Process Parameters :: Laser power (W)` | object | 2101 | 3.93 | 2096 | 5 | 104 | 20 | 200 | 2000 |
| `Process Parameters :: Laser speed (mm/s)` | object | 2050 | 6.26 | 2045 | 5 | 187 | 20 | 800 | 4500 |
| `Process Parameters :: Layer thickness (um)` | object | 2040 | 6.72 | 2036 | 4 | 15 | 20 | 40 | 200 |
| `Process Parameters :: Hatch spacing (um)` | object | 1872 | 14.40 | 1862 | 10 | 61 | 0 | 100 | 800 |
| `Process Parameters :: Beam size (um)` | object | 1622 | 25.83 | 1621 | 1 | 30 | 30 | 100 | 700 |
| `Process Parameters :: Focus Offset  (mm)` | object | 389 | 82.21 | 385 | 4 | 14 | -4 | 0 | 80 |
| `Process Parameters :: Scanning strategy` | object | 1567 | 28.35 | 0 | 1567 | 26 | - | - | - |
| `Process Parameters :: layer rotation (degree)` | float64 | 1341 | 38.68 | 1341 | 0 | 21 | 0 | 67 | 180 |
| `Process Parameters :: Island/Stripe size (mm)` | object | 196 | 91.04 | 135 | 61 | 17 | 2 | 5 | 8 |
| `Process Parameters :: Build plate temperature (°C)` | object | 663 | 69.68 | 659 | 4 | 14 | 25 | 100 | 770 |
| `Energy density :: Linear energy density (J/m)` | float64 | 1799 | 17.74 | 1799 | 0 | 464 | 33.33 | 272.7 | 4.667e+04 |
| `Energy density :: Area energy density (J/mm2)` | object | 1291 | 40.97 | 1191 | 100 | 452 | 0.25 | 2.969 | 150 |
| `Energy density :: Volumetric energy density (J/mm3)` | object | 2024 | 7.45 | 1918 | 106 | 777 | 4.6 | 68.61 | 7977 |
| `Density measurement :: Density measurement method (e.g. optical microscope, xCT, etc)` | object | 1102 | 49.61 | 0 | 1102 | 17 | - | - | - |
| `Density measurement :: Density/Consolidation (%)` | object | 1646 | 24.74 | 1642 | 4 | 767 | 0 | 98.97 | 100 |
| `Density measurement :: Error` | object | 240 | 89.03 | 239 | 1 | 72 | 0.0005 | 0.38 | 100 |
| `Heat Treatment :: Treated (HIP/Y/N)` | object | 1323 | 39.51 | 0 | 1323 | 4 | - | - | - |
| `Heat Treatment :: Temperature (°C)` | object | 379 | 82.67 | 376 | 3 | 51 | 250 | 900 | 1250 |
| `Heat Treatment :: Time (Hrs)` | object | 373 | 82.94 | 370 | 3 | 20 | 0.25 | 2 | 24 |
| `Heat Treatment :: Pressure (bar)` | object | 91 | 95.84 | 86 | 5 | 10 | 0.0015 | 100 | 1500 |
| `Heat Treatment :: Cooling` | object | 162 | 92.59 | 20 | 142 | 12 | 3 | 40 | 40 |
| `Heat Treatment :: Temperature 2 (°C)` | float64 | 148 | 93.23 | 148 | 0 | 16 | 160 | 635 | 1175 |
| `Heat Treatment :: Time 2 (Hrs)` | float64 | 148 | 93.23 | 148 | 0 | 11 | 0.5 | 7 | 28 |
| `Heat Treatment :: Temperature 3 (°C)` | object | 43 | 98.03 | 41 | 2 | 3 | 620 | 620 | 650 |
| `Heat Treatment :: Time 3 (Hrs)` | object | 42 | 98.08 | 41 | 1 | 7 | 1 | 8 | 80 |
| `Heat Treatment :: Cooling (2)` | object | 39 | 98.22 | 0 | 39 | 4 | - | - | - |
| `Hardness :: HARDNESS (HV)` | float64 | 398 | 81.80 | 398 | 0 | 244 | 116 | 290 | 1275 |
| `Hardness :: error` | float64 | 282 | 87.11 | 282 | 0 | 51 | 1 | 25 | 400 |
| `Tensile data :: Test Temerature` | object | 1246 | 43.03 | 1129 | 117 | 9 | 25 | 25 | 850 |
| `Tensile data :: Build direction` | object | 692 | 68.36 | 10 | 682 | 6 | 45 | 45 | 45 |
| `Tensile data :: Yield strength (MPa)` | float64 | 616 | 71.83 | 616 | 0 | 413 | 12 | 623 | 1725 |
| `Tensile data :: Error` | float64 | 334 | 84.73 | 334 | 0 | 63 | 1 | 12 | 91 |
| `Tensile data :: Ultimate tensile strength (MPa)` | float64 | 669 | 69.41 | 669 | 0 | 482 | 14 | 883 | 1725 |
| `Tensile data :: Error (2)` | float64 | 336 | 84.64 | 336 | 0 | 68 | 0 | 13 | 240 |
| `Tensile data :: Enlongation (%)` | float64 | 658 | 69.91 | 658 | 0 | 343 | 0.8 | 16 | 100 |
| `Tensile data :: Error (3)` | object | 323 | 85.23 | 322 | 1 | 77 | 0.08 | 1.247 | 10 |
| `Tensile data :: Youngs modulus(Gpa)` | float64 | 164 | 92.50 | 164 | 0 | 85 | 0.54 | 112.9 | 214 |
| `Tensile data :: error` | float64 | 113 | 94.83 | 113 | 0 | 33 | 0 | 3.1 | 30.2 |
| `Creep data :: Creep loading conditions` | object | 0 | 100.00 | 0 | 0 | 0 | - | - | - |
| `Creep data :: Creep life` | object | 0 | 100.00 | 0 | 0 | 0 | - | - | - |
| `Fatigue data :: Stress/Strain Control` | object | 199 | 90.90 | 0 | 199 | 2 | - | - | - |
| `Fatigue data :: Max Stress/Strain` | float64 | 199 | 90.90 | 199 | 0 | 93 | 55 | 220 | 699.2 |
| `Fatigue data :: R value` | float64 | 194 | 91.13 | 194 | 0 | 3 | -1 | 0.1 | 0.1 |
| `Fatigue data :: Fatigue Life` | float64 | 199 | 90.90 | 199 | 0 | 194 | 2205 | 2.384e+05 | 5.043e+07 |
| `Fatigue data :: _EMPTY_51` | object | 0 | 100.00 | 0 | 0 | 0 | - | - | - |
