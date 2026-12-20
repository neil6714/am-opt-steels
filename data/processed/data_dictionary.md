# Data Dictionary (`am-opt-steels`)

| Column | Unit | Category | Description |
|---|---|---|---|
| `alloy` | - | Identifier | Canonical alloy designation |
| `alloy_class` | - | Metadata | Broad alloy class (Fe-based steel, Ni-based superalloy, Ti/Al/Cu-based, HEA, BMG) |
| `study_id` | - | Group ID | Normalized DOI or author-year study identifier used for GroupKFold leakage control |
| `P_W` | W | Process | Nominal laser power |
| `v_mm_s` | mm/s | Process | Laser scanning speed |
| `h_mm` | mm | Process | Hatch spacing (converted from um in Dovgyy et al. v1.1) |
| `l_mm` | mm | Process | Layer thickness (converted from um in Dovgyy et al. v1.1) |
| `spot_size_mm` | mm | Process/Context | Laser beam spot diameter |
| `build_rate_mm3_s` | mm^3/s | Derived Process | Volumetric build rate `v_mm_s * h_mm * l_mm` |
| `VED_J_mm3` | J/mm^3 | Baseline Only | Volumetric energy density `P_W / (v_mm_s * h_mm * l_mm)` (ablation baseline) |
| `LED_J_m` | J/m | Derived Process | Linear energy density `1000 * P_W / v_mm_s` |
| `geometric_factor` | deg or - | Context (Barrionuevo) | Scan geometry / angle factor reported in Barrionuevo et al. (2025) |
| `d50_um` | um | Context (Barrionuevo) | Median powder particle diameter |
| `atmosphere` | - | Context (Barrionuevo) | Build chamber shielding gas |
| `density_method` | - | Context | Relative density measurement technique (e.g., Archimedes, optical, xCT) |
| `printer_model` | - | Context | LPBF system model |
| `heat_treated` | - | Context (Dovgyy) | Post-build heat-treatment status (`N`, `Y`, `HIP`, `Unknown`) |
| `build_direction` | - | Context (Dovgyy) | Tensile specimen orientation relative to build direction |
| `r_bar` | Angstrom | Composition | Atomic-fraction-weighted mean metallic/atomic radius (pymatgen) |
| `delta_r` | % | Composition | Atomic size mismatch `100 * sqrt(sum c_i (1 - r_i / r_bar)^2)` |
| `VEC` | - | Composition | Valence electron concentration |
| `chi_bar` | Pauling | Composition | Atomic-fraction-weighted mean Pauling electronegativity |
| `delta_chi` | Pauling | Composition | Pauling electronegativity standard deviation |
| `dS_mix` | J/(mol*K) | Composition | Ideal configurational mixing entropy `-R sum c_i ln c_i` |
| `M_bar` | g/mol | Composition | Mean molar mass |
| `T_m_rom` | K | Composition | Rule-of-mixtures elemental melting point |
| `k_rom_W_mK` | W/(m*K) | Composition | Rule-of-mixtures elemental room-temperature thermal conductivity |
| `RD_pct` | % | Target | Relative density / consolidation |
| `hardness_HV` | HV | Target (Dovgyy) | Vickers hardness |
| `YS_MPa` | MPa | Target (Dovgyy) | Tensile yield strength |
| `UTS_MPa` | MPa | Target (Dovgyy) | Ultimate tensile strength |
| `EL_pct` | % | Target (Dovgyy) | Elongation at fracture |
| `E_GPa` | GPa | Target (Dovgyy) | Young's modulus |
| `fatigue_life_cycles` | cycles | Target (Dovgyy) | Fatigue life |
