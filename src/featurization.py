"""STAGE 1b: Physics-informed composition featurization via pymatgen.

Converts literature-verified nominal wt.% compositions (or exact nominal
molar stoichiometry for HEAs/BMGs) into atomic fractions and computes
thermophysical/electronic descriptors:
  - r_bar [A]: atomic-fraction-weighted mean atomic radius
  - delta_r [%]: atomic size mismatch parameter
  - VEC [-]: valence electron concentration
  - chi_bar [-]: mean Pauling electronegativity
  - delta_chi [-]: electronegativity mismatch (std. dev.)
  - dS_mix [J/(mol*K)]: ideal configurational mixing entropy
  - M_bar [g/mol]: mean molar mass
  - T_m_rom [K]: rule-of-mixtures melting point
  - k_rom_W_mK [W/(m*K)]: rule-of-mixtures thermal conductivity (298 K elemental)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pymatgen.core import Composition, Element

R_GAS = 8.314462618  # J / (mol * K)

# Literature elemental valence electron concentrations (VEC, Guo et al. 2011)
# (s + d valence electrons for transition metals; total valence for p/s-block)
VEC_TABLE: dict[str, float] = {
    "H": 1.0, "B": 3.0, "C": 4.0, "N": 5.0, "O": 6.0, "P": 5.0, "S": 6.0,
    "Mg": 2.0, "Al": 3.0, "Si": 4.0,
    "Ti": 4.0, "V": 5.0, "Cr": 6.0, "Mn": 7.0, "Fe": 8.0, "Co": 9.0, "Ni": 10.0, "Cu": 11.0,
    "Zr": 4.0, "Nb": 5.0, "Mo": 6.0, "Pd": 10.0, "W": 6.0,
}

# Elemental room-temperature thermal conductivity k [W/(m*K)] (CRC Handbook / WebElements)
K_THERM_TABLE: dict[str, float] = {
    "B": 27.0, "C": 129.0, "N": 0.026, "P": 0.236, "S": 0.205,
    "Mg": 156.0, "Al": 237.0, "Si": 149.0,
    "Ti": 21.9, "V": 30.7, "Cr": 93.9, "Mn": 7.81, "Fe": 80.4, "Co": 100.0, "Ni": 90.9, "Cu": 401.0,
    "Zr": 22.6, "Nb": 53.7, "Mo": 138.0, "Pd": 71.8, "W": 173.0,
}

# Elemental melting points T_m [K] (CRC Handbook; fallback to pymatgen)
TM_FALLBACK: dict[str, float] = {
    "C": 3823.0,  # sublimation / graphitic reference
    "P": 317.3,
    "S": 388.4,
    "N": 63.15,
    "B": 2349.0,
}


def get_atomic_radius_angstrom(el: Element) -> float:
    """Preferred metallic/empirical radius [A] consistent across alloy elements."""
    if el.metallic_radius is not None:
        return float(el.metallic_radius)
    if el.atomic_radius is not None:
        return float(el.atomic_radius)
    if el.atomic_radius_calculated is not None:
        return float(el.atomic_radius_calculated)
    raise ValueError(f"No atomic radius available for element {el.symbol}")


def get_melting_point_K(el: Element) -> float:
    if el.symbol in TM_FALLBACK:
        return TM_FALLBACK[el.symbol]
    if el.melting_point is not None:
        return float(el.melting_point)
    raise ValueError(f"No melting point available for element {el.symbol}")


def alloy_to_fractions(spec: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Return (wt_frac_dict, at_frac_dict) both verified to sum to 1.0."""
    basis = spec["basis"]
    if basis == "nominal_wt_pct":
        wt_pct = {k: float(v) for k, v in spec["composition_wt_pct"].items()}
        total = sum(wt_pct.values())
        assert abs(total - 100.0) < 1e-6, f"wt.% sum {total} != 100.0"
        wt_frac = {k: v / 100.0 for k, v in wt_pct.items()}
        # Convert wt. fraction -> moles -> atomic fraction via pymatgen atomic masses
        moles = {el: wf / float(Element(el).atomic_mass) for el, wf in wt_frac.items()}
        m_sum = sum(moles.values())
        at_frac = {el: m / m_sum for el, m in moles.items()}
    elif basis == "formula_at_ratio":
        comp = Composition(spec["formula"])
        frac_comp = comp.fractional_composition
        at_frac = {str(el): float(frac_comp[el]) for el in frac_comp.elements}
        masses = {el: af * float(Element(el).atomic_mass) for el, af in at_frac.items()}
        w_sum = sum(masses.values())
        wt_frac = {el: m / w_sum for el, m in masses.items()}
    else:
        raise ValueError(f"Unknown composition basis: {basis}")

    assert abs(sum(wt_frac.values()) - 1.0) < 1e-9
    assert abs(sum(at_frac.values()) - 1.0) < 1e-9
    return wt_frac, at_frac


def compute_descriptors(alloy_name: str, spec: dict[str, Any]) -> dict[str, Any]:
    wt_frac, at_frac = alloy_to_fractions(spec)
    els = [Element(sym) for sym in at_frac.keys()]
    cs = np.array([at_frac[e.symbol] for e in els], dtype=float)

    radii = np.array([get_atomic_radius_angstrom(e) for e in els], dtype=float)
    vecs = np.array([VEC_TABLE[e.symbol] for e in els], dtype=float)
    chis = np.array([float(e.X) for e in els], dtype=float)
    masses = np.array([float(e.atomic_mass) for e in els], dtype=float)
    tms = np.array([get_melting_point_K(e) for e in els], dtype=float)
    ks = np.array([K_THERM_TABLE[e.symbol] for e in els], dtype=float)

    r_bar = float(np.sum(cs * radii))
    delta_r = float(100.0 * np.sqrt(np.sum(cs * (1.0 - radii / r_bar) ** 2)))
    vec_bar = float(np.sum(cs * vecs))
    chi_bar = float(np.sum(cs * chis))
    delta_chi = float(np.sqrt(np.sum(cs * (chis - chi_bar) ** 2)))
    dS_mix = float(-R_GAS * np.sum(cs * np.log(np.clip(cs, 1e-15, 1.0))))
    M_bar = float(np.sum(cs * masses))
    T_m_rom = float(np.sum(cs * tms))
    k_rom = float(np.sum(cs * ks))

    return {
        "alloy": alloy_name,
        "alloy_class": spec["alloy_class"],
        "composition_basis": spec["basis"],
        "wt_frac_sum": float(sum(wt_frac.values())),
        "at_frac_sum": float(sum(at_frac.values())),
        "r_bar": r_bar,
        "delta_r": delta_r,
        "VEC": vec_bar,
        "chi_bar": chi_bar,
        "delta_chi": delta_chi,
        "dS_mix": dS_mix,
        "M_bar": M_bar,
        "T_m_rom": T_m_rom,
        "k_rom_W_mK": k_rom,
    }


DESCRIPTOR_COLS = [
    "r_bar", "delta_r", "VEC", "chi_bar", "delta_chi",
    "dS_mix", "M_bar", "T_m_rom", "k_rom_W_mK",
]


def write_data_dictionary(path: Path) -> None:
    content = """# Data Dictionary (`am-opt-steels`)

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
"""
    path.write_text(content)


def write_curation_report(
    path: Path,
    curation_log: list[dict[str, Any]],
    desc_df: pd.DataFrame,
    df_dens: pd.DataFrame,
    df_mech: pd.DataFrame,
) -> None:
    lines = [
        "# Data Curation and Physics-Informed Featurization Report",
        "",
        "## 1. Row-Filtering and Cleaning Audit Log",
        "",
        "| Dataset | Step | Rows Before | Rows After | Dropped | Details |",
        "|---|---|---:|---:|---:|---|",
    ]
    for entry in curation_log:
        lines.append(
            f"| `{entry['dataset']}` | `{entry['step']}` | {entry['rows_before']} | "
            f"{entry['rows_after']} | {entry.get('rows_dropped', 0)} | {entry['note']} |"
        )

    lines.extend([
        "",
        "## 2. Curated Dataset Dimensions",
        "",
        f"- **Barrionuevo et al. (2025) density dataset (`featurized_density.parquet`)**: "
        f"`n = {len(df_dens)}` rows, `{df_dens['alloy'].nunique()}` alloys, `{df_dens['study_id'].nunique()}` unique studies.",
        f"- **Dovgyy et al. (v1.1) mechanical dataset (`featurized_mechanical.parquet`)**: "
        f"`n = {len(df_mech)}` rows, `{df_mech['alloy'].nunique()}` alloys, `{df_mech['study_id'].nunique()}` unique studies.",
        "",
        "### Non-null Target Coverage in Dovgyy et al. (v1.1) Curated Table",
        "",
        "| Target | Non-null n | Min | Median | Max |",
        "|---|---:|---:|---:|---:|",
    ])
    for col in ["RD_pct", "hardness_HV", "YS_MPa", "UTS_MPa", "EL_pct", "E_GPa", "fatigue_life_cycles"]:
        s = df_mech[col].dropna()
        lines.append(f"| `{col}` | {len(s)} | {s.min():.3g} | {s.median():.3g} | {s.max():.3g} |")

    lines.extend([
        "",
        "## 3. Physics-Informed Composition Descriptors (Verified Conservation)",
        "",
        "| Alloy | Class | wt.sum | at.sum | r_bar [A] | delta_r [%] | VEC | chi_bar | dS_mix [J/mol/K] | T_m_rom [K] | k_rom [W/m/K] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, row in desc_df.sort_values(["alloy_class", "alloy"]).iterrows():
        lines.append(
            f"| `{row['alloy']}` | {row['alloy_class']} | {row['wt_frac_sum']:.6f} | {row['at_frac_sum']:.6f} | "
            f"{row['r_bar']:.3f} | {row['delta_r']:.2f} | {row['VEC']:.2f} | {row['chi_bar']:.3f} | "
            f"{row['dS_mix']:.2f} | {row['T_m_rom']:.0f} | {row['k_rom_W_mK']:.1f} |"
        )

    lines.extend([
        "",
        "## 4. Methodological Caveat",
        "",
        "All composition descriptors are computed from literature-verified nominal specifications or nominal molar stoichiometries ",
        "rather than lot-specific ICP-OES/XRF powder chemistry measurements. Rule-of-mixtures proxies (`T_m_rom`, `k_rom_W_mK`) ",
        "omit liquid-phase mixing enthalpies, latent heats, and temperature-dependent laser absorptivity.",
    ])
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    nom = yaml.safe_load(Path(cfg["paths"]["nominal_compositions"]).read_text())["alloys"]

    df_dens = pd.read_parquet(cfg["paths"]["density_curated"])
    df_mech = pd.read_parquet(cfg["paths"]["mechanical_curated"])

    missing_dens = set(df_dens["alloy"].unique()) - set(nom.keys())
    missing_mech = set(df_mech["alloy"].unique()) - set(nom.keys())
    assert not missing_dens, f"Unmapped alloys in density dataset: {missing_dens}"
    assert not missing_mech, f"Unmapped alloys in mechanical dataset: {missing_mech}"

    desc_rows = [compute_descriptors(name, spec) for name, spec in nom.items()]
    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv(Path(cfg["paths"]["processed_dir"]) / "alloy_descriptors.csv", index=False)

    df_dens_feat = df_dens.merge(desc_df, on="alloy", how="left", validate="many_to_one")
    df_mech_feat = df_mech.merge(desc_df, on="alloy", how="left", validate="many_to_one")

    assert len(df_dens_feat) == len(df_dens)
    assert len(df_mech_feat) == len(df_mech)
    assert df_dens_feat[DESCRIPTOR_COLS].notna().all().all()
    assert df_mech_feat[DESCRIPTOR_COLS].notna().all().all()

    dens_out = Path(cfg["paths"]["density_featurized"])
    mech_out = Path(cfg["paths"]["mechanical_featurized"])
    df_dens_feat.to_parquet(dens_out, index=False)
    df_mech_feat.to_parquet(mech_out, index=False)

    dict_path = Path(cfg["paths"]["processed_dir"]) / "data_dictionary.md"
    write_data_dictionary(dict_path)

    curation_log = json.loads((Path(cfg["paths"]["reports_dir"]) / "curation_log.json").read_text())["logs"]
    rep_path = Path(cfg["paths"]["reports_dir"]) / "curation_report.md"
    write_curation_report(rep_path, curation_log, desc_df, df_dens_feat, df_mech_feat)

    print(f"Saved {dens_out}: shape={df_dens_feat.shape}")
    print(f"Saved {mech_out}: shape={df_mech_feat.shape}")
    print(f"Saved {dict_path} and {rep_path}")
    print(f"All {len(desc_df)} alloys passed wt_frac_sum=1.0 and at_frac_sum=1.0 checks.")


if __name__ == "__main__":
    main()
