"""STAGE 1a: Empirical data ingestion and curation for LPBF workbooks.

Reads raw Excel files strictly in read-only mode, standardizes SI units,
records every filtering/coercion step, and emits separate curated Parquet
tables for Barrionuevo et al. (2025) and Dovgyy et al. (v1.1) without
artificial cross-dataset merging.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import yaml


MATERIAL_CANON_MAP: dict[str, str] = {
    "TI6AL4V": "Ti6Al4V",
    "TI6Al4V": "Ti6Al4V",
    "Ti6Al4V": "Ti6Al4V",
    "316L": "316L",
    "18Ni300": "18Ni300",
    "IN718": "IN718",
    "IN625": "IN625",
    "AlSi10Mg": "AlSi10Mg",
    "CuCrZr": "CuCrZr",
    "Hastelloy X": "Hastelloy X",
    "CoCrFeNiMn": "CoCrFeNiMn",
    "CoCrFeNi": "CoCrFeNi",
    "AlCoCrFeNi": "AlCoCrFeNi",
    "Al0.3CoCrFeNi": "Al0.3CoCrFeNi",
    "Al0.5FeCoCrNi": "Al0.5FeCoCrNi",
    "Al0.5Cr0.9FeNi2.5V0.2": "Al0.5Cr0.9FeNi2.5V0.2",
    "Co1.5CrFeNi1.5Ti0.5Mo0.1": "Co1.5CrFeNi1.5Ti0.5Mo0.1",
    "Ni6Cr4WFe9Ti": "Ni6Cr4WFe9Ti",
}


def canonicalize_material(raw: Any) -> str:
    s = str(raw).strip()
    s_nobrace = re.sub(r"[_{}\s]", "", s)
    if s in MATERIAL_CANON_MAP:
        return MATERIAL_CANON_MAP[s]
    if s.upper() == "TI6AL4V":
        return "Ti6Al4V"
    if s_nobrace.startswith("Zr52.5Cu17.9Ni14.6Al10Ti5"):
        return "Zr52.5Cu17.9Ni14.6Al10Ti5"
    if s_nobrace.startswith("Pd43Ni10Cu27P20"):
        return "Pd43Ni10Cu27P20"
    if s_nobrace.startswith("Fe54.35Cr18.47Mn2.05Mo13.93W5.77B3.22C0.90Si1.32"):
        return "Fe54.35Cr18.47Mn2.05Mo13.93W5.77B3.22C0.90Si1.32"
    return s


def normalize_text(val: Any) -> str:
    if pd.isna(val):
        return "Unknown"
    s = str(val).replace("\xa0", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s if s and s.upper() not in {"NI", "N/A", "NAN", "-"} else "Unknown"


def normalize_doi(val: Any) -> str:
    if pd.isna(val):
        return "Unknown"
    s = str(val).replace("\xa0", " ").strip().lower()
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s)
    s = s.rstrip("/")
    return s if s else "Unknown"


def clean_numeric_double_dot(series: pd.Series) -> tuple[pd.Series, int]:
    """Repair unambiguous double-dot decimal typos (e.g., '99..93' -> '99.93') and log count."""
    n_repaired = 0
    out = []
    for v in series:
        if isinstance(v, str) and ".." in v:
            fixed = re.sub(r"\.{2,}", ".", v.strip())
            try:
                out.append(float(fixed))
                n_repaired += 1
                continue
            except ValueError:
                pass
        out.append(v)
    return pd.to_numeric(pd.Series(out, index=series.index), errors="coerce"), n_repaired


def ingest_barrionuevo(raw_path: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Ingest Barrionuevo et al. (2025) LPBF density dataset."""
    log: list[dict[str, Any]] = []
    df_raw = pd.read_excel(raw_path, sheet_name="data", engine="openpyxl")
    n0 = len(df_raw)
    log.append({"dataset": "barrionuevo_2025", "step": "raw_load", "rows_before": n0, "rows_after": n0, "note": "Loaded sheet 'data'"})

    df = pd.DataFrame({
        "row_id_raw": df_raw["No."].astype(int),
        "alloy": df_raw["Material"].apply(canonicalize_material),
        "study_id": df_raw["DOI"].apply(normalize_doi),
        "doi_raw": df_raw["DOI"].astype(str).str.strip(),
        "density_method": df_raw["Density Measurement Method"].apply(normalize_text),
        "atmosphere": df_raw["Atmosphere"].apply(normalize_text),
        "printed_geom": df_raw["Printed Geom."].apply(normalize_text),
        "printer_model": df_raw["Printer Model"].apply(normalize_text),
        "P_W": pd.to_numeric(df_raw["Laser Power (W)"], errors="coerce"),
        "v_mm_s": pd.to_numeric(df_raw["Scan Speed (mm/s)"], errors="coerce"),
        "h_mm": pd.to_numeric(df_raw["Hatch space (mm)"], errors="coerce"),
        "l_mm": pd.to_numeric(df_raw["Layer thickness (mm)"], errors="coerce"),
        "spot_size_mm": pd.to_numeric(df_raw["Spot size (mm)"], errors="coerce"),
        "geometric_factor": pd.to_numeric(df_raw["Geometric Factor"], errors="coerce"),
        "d50_um": pd.to_numeric(df_raw["D50 μm"], errors="coerce"),
        "RD_pct": pd.to_numeric(df_raw["RD (%)"], errors="coerce"),
    })

    # Physical validity filter: strictly positive process parameters and RD in (0, 100]
    before = len(df)
    valid = (
        df["P_W"].gt(0) & df["v_mm_s"].gt(0) & df["h_mm"].gt(0)
        & df["l_mm"].gt(0) & df["l_mm"].le(0.10)
        & df["RD_pct"].gt(0) & df["RD_pct"].le(100.0)
        & df[["P_W", "v_mm_s", "h_mm", "l_mm", "RD_pct"]].notna().all(axis=1)
    )
    df = df.loc[valid].reset_index(drop=True)
    log.append({
        "dataset": "barrionuevo_2025",
        "step": "physical_bounds_filter",
        "rows_before": before,
        "rows_after": len(df),
        "rows_dropped": before - len(df),
        "note": "Require P_W, v_mm_s, h_mm > 0, l_mm in (0, 0.10] mm (standard LPBF <= 100 um), and RD_pct in (0, 100]",
    })

    # Derived physics columns (VED strictly for ablation baseline)
    df["VED_J_mm3"] = df["P_W"] / (df["v_mm_s"] * df["h_mm"] * df["l_mm"])
    df["LED_J_m"] = 1000.0 * df["P_W"] / df["v_mm_s"]
    df["build_rate_mm3_s"] = df["v_mm_s"] * df["h_mm"] * df["l_mm"]
    df["dataset_source"] = "barrionuevo_2025"

    # Flag exact duplicate process+target+alloy rows (do not silently drop; record count)
    dup_count = int(df.duplicated(subset=["alloy", "P_W", "v_mm_s", "h_mm", "l_mm", "RD_pct", "study_id"]).sum())
    log.append({
        "dataset": "barrionuevo_2025",
        "step": "duplicate_audit",
        "rows_before": len(df),
        "rows_after": len(df),
        "rows_dropped": 0,
        "note": f"Exact (alloy, P, v, h, l, RD, study_id) duplicates retained for provenance: {dup_count}",
    })

    return df, log


def ingest_dovgyy(raw_path: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Ingest Dovgyy et al. (v1.1) LPBF process-property dataset."""
    log: list[dict[str, Any]] = []
    wb = openpyxl.load_workbook(raw_path, data_only=True)
    ws = wb["Sheet1"]
    max_row, max_col = ws.max_row, ws.max_column

    r1 = [ws.cell(1, c).value for c in range(1, max_col + 1)]
    r2 = [ws.cell(2, c).value for c in range(1, max_col + 1)]
    grp = []
    cur = "Ungrouped"
    for v in r1:
        if v is not None and str(v).strip():
            cur = str(v).strip()
        grp.append(cur)

    headers = []
    seen: dict[str, int] = {}
    for idx, (g, h) in enumerate(zip(grp, r2), start=1):
        hc = "" if h is None else str(h).replace("\n", " ").strip()
        label = f"{g} :: {hc}" if hc else f"{g} :: _EMPTY_{idx}"
        seen[label] = seen.get(label, 0) + 1
        if seen[label] > 1:
            label = f"{label} ({seen[label]})"
        headers.append(label)

    data_rows = []
    excel_rows = []
    for r in range(3, max_row + 1):
        vals = [ws.cell(r, c).value for c in range(1, max_col + 1)]
        if any(v is not None for v in vals):
            data_rows.append(vals)
            excel_rows.append(r)
    wb.close()

    df_raw = pd.DataFrame(data_rows, columns=headers)
    n0 = len(df_raw)
    log.append({"dataset": "dovgyy_2022", "step": "raw_load", "rows_before": n0, "rows_after": n0, "note": "Loaded sheet 'Sheet1' (2-row header, data_only=True)"})

    # Forward-fill merged 'Link to paper' within contiguous same-author blocks
    author_raw = df_raw["Paper :: Author's last name"].astype(str).str.strip()
    link_raw = df_raw["Paper :: Link to paper"].copy()
    n_link_missing_before = int(link_raw.isna().sum())
    # Fill missing link only if author matches previous row
    filled_links = link_raw.tolist()
    for i in range(1, len(filled_links)):
        if (filled_links[i] is None or (isinstance(filled_links[i], float) and np.isnan(filled_links[i]))) and author_raw.iloc[i] == author_raw.iloc[i - 1]:
            filled_links[i] = filled_links[i - 1]
    n_link_filled = n_link_missing_before - int(pd.Series(filled_links).isna().sum())
    log.append({
        "dataset": "dovgyy_2022",
        "step": "ffill_merged_study_links",
        "rows_before": n0,
        "rows_after": n0,
        "note": f"Forward-filled {n_link_filled} merged 'Link to paper' cells within identical contiguous author blocks",
    })

    # Build canonical study_id from normalized link (fallback to author_year)
    year_num = pd.to_numeric(df_raw["Paper :: Year"], errors="coerce")
    study_ids = []
    for lnk, auth, yr in zip(filled_links, author_raw, year_num):
        if lnk is not None and not (isinstance(lnk, float) and np.isnan(lnk)) and str(lnk).strip():
            study_ids.append(normalize_doi(lnk))
        else:
            y_str = str(int(yr)) if pd.notna(yr) else "unk"
            study_ids.append(f"{auth.lower()}_{y_str}")

    rd_clean, n_rd_repaired = clean_numeric_double_dot(df_raw["Density measurement :: Density/Consolidation (%)"])
    log.append({
        "dataset": "dovgyy_2022",
        "step": "repair_double_dot_typos",
        "rows_before": n0,
        "rows_after": n0,
        "note": f"Repaired {n_rd_repaired} double-dot decimal typos in 'Density/Consolidation (%)' (e.g., '99..93' -> 99.93)",
    })

    # Convert um -> mm for layer thickness and hatch spacing
    h_um = pd.to_numeric(df_raw["Process Parameters :: Hatch spacing (um)"], errors="coerce")
    l_um = pd.to_numeric(df_raw["Process Parameters :: Layer thickness (um)"], errors="coerce")
    beam_um = pd.to_numeric(df_raw["Process Parameters :: Beam size (um)"], errors="coerce")

    ht_raw = df_raw["Heat Treatment :: Treated (HIP/Y/N)"].apply(lambda x: str(x).strip().upper() if pd.notna(x) else "Unknown")
    ht_raw = ht_raw.replace({"NAN": "Unknown", "": "Unknown"})

    build_dir = df_raw["Tensile data :: Build direction"].apply(normalize_text)
    test_temp = pd.to_numeric(df_raw["Tensile data :: Test Temerature"], errors="coerce")

    df = pd.DataFrame({
        "excel_row": excel_rows,
        "alloy": df_raw["Material :: Material"].apply(canonicalize_material),
        "author": author_raw,
        "year": year_num,
        "study_id": study_ids,
        "printer_manufacturer": df_raw["Printer used :: Manufacturer"].apply(normalize_text),
        "printer_model": df_raw["Printer used :: Model"].apply(normalize_text),
        "P_W": pd.to_numeric(df_raw["Process Parameters :: Laser power (W)"], errors="coerce"),
        "v_mm_s": pd.to_numeric(df_raw["Process Parameters :: Laser speed (mm/s)"], errors="coerce"),
        "h_mm": h_um / 1000.0,
        "l_mm": l_um / 1000.0,
        "spot_size_mm": beam_um / 1000.0,
        "scan_strategy": df_raw["Process Parameters :: Scanning strategy"].apply(normalize_text),
        "layer_rotation_deg": pd.to_numeric(df_raw["Process Parameters :: layer rotation (degree)"], errors="coerce"),
        "build_plate_temp_C": pd.to_numeric(df_raw["Process Parameters :: Build plate temperature (°C)"], errors="coerce"),
        "density_method": df_raw["Density measurement :: Density measurement method (e.g. optical microscope, xCT, etc)"].apply(normalize_text),
        "RD_pct": rd_clean,
        "heat_treated": ht_raw,
        "hardness_HV": pd.to_numeric(df_raw["Hardness :: HARDNESS (HV)"], errors="coerce"),
        "test_temp_C": test_temp,
        "build_direction": build_dir,
        "YS_MPa": pd.to_numeric(df_raw["Tensile data :: Yield strength (MPa)"], errors="coerce"),
        "UTS_MPa": pd.to_numeric(df_raw["Tensile data :: Ultimate tensile strength (MPa)"], errors="coerce"),
        "EL_pct": pd.to_numeric(df_raw["Tensile data :: Enlongation (%)"], errors="coerce"),
        "E_GPa": pd.to_numeric(df_raw["Tensile data :: Youngs modulus(Gpa)"], errors="coerce"),
        "fatigue_control": df_raw["Fatigue data :: Stress/Strain Control"].apply(normalize_text),
        "fatigue_max_stress_strain": pd.to_numeric(df_raw["Fatigue data :: Max Stress/Strain"], errors="coerce"),
        "fatigue_R": pd.to_numeric(df_raw["Fatigue data :: R value"], errors="coerce"),
        "fatigue_life_cycles": pd.to_numeric(df_raw["Fatigue data :: Fatigue Life"], errors="coerce"),
    })

    # Physical validity filter on RD_pct: set RD<=0 or RD>100 to NaN and log
    n_rd_oob = int((df["RD_pct"].notna() & ((df["RD_pct"] <= 0) | (df["RD_pct"] > 100.0))).sum())
    df.loc[df["RD_pct"].le(0) | df["RD_pct"].gt(100.0), "RD_pct"] = np.nan
    log.append({
        "dataset": "dovgyy_2022",
        "step": "rd_physical_bounds_to_nan",
        "rows_before": len(df),
        "rows_after": len(df),
        "rows_dropped": 0,
        "note": f"Coerced {n_rd_oob} physically invalid RD_pct entries (<=0 or >100%) to NaN",
    })

    # Require strictly positive (P_W, v_mm_s, h_mm, l_mm)
    before = len(df)
    valid_proc = (
        df[["P_W", "v_mm_s", "h_mm", "l_mm"]].notna().all(axis=1)
        & df["P_W"].gt(0) & df["v_mm_s"].gt(0) & df["h_mm"].gt(0)
        & df["l_mm"].gt(0) & df["l_mm"].le(0.10)
    )
    df = df.loc[valid_proc].reset_index(drop=True)
    log.append({
        "dataset": "dovgyy_2022",
        "step": "valid_process_parameters_filter",
        "rows_before": before,
        "rows_after": len(df),
        "rows_dropped": before - len(df),
        "note": "Require non-null, strictly positive (P_W, v_mm_s, h_mm) and l_mm in (0, 0.10] mm",
    })

    # Require at least one valid empirical target
    before = len(df)
    target_cols = ["RD_pct", "hardness_HV", "YS_MPa", "UTS_MPa", "EL_pct", "E_GPa", "fatigue_life_cycles"]
    has_target = df[target_cols].notna().any(axis=1)
    df = df.loc[has_target].reset_index(drop=True)
    log.append({
        "dataset": "dovgyy_2022",
        "step": "require_any_target",
        "rows_before": before,
        "rows_after": len(df),
        "rows_dropped": before - len(df),
        "note": f"Require at least one non-null property among {target_cols}",
    })

    df["VED_J_mm3"] = df["P_W"] / (df["v_mm_s"] * df["h_mm"] * df["l_mm"])
    df["LED_J_m"] = 1000.0 * df["P_W"] / df["v_mm_s"]
    df["build_rate_mm3_s"] = df["v_mm_s"] * df["h_mm"] * df["l_mm"]
    df["dataset_source"] = "dovgyy_2022"

    return df, log


def main() -> None:
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    out_dir = Path(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)

    df_dens, log_dens = ingest_barrionuevo(Path(cfg["paths"]["density_raw"]))
    df_mech, log_mech = ingest_dovgyy(Path(cfg["paths"]["mechanical_raw"]))

    dens_path = Path(cfg["paths"]["density_curated"])
    mech_path = Path(cfg["paths"]["mechanical_curated"])
    df_dens.to_parquet(dens_path, index=False)
    df_mech.to_parquet(mech_path, index=False)

    curation_log = {"logs": log_dens + log_mech}
    (rep_dir / "curation_log.json").write_text(json.dumps(curation_log, indent=2))

    print(f"Saved {dens_path}: shape={df_dens.shape}, alloys={df_dens['alloy'].value_counts().to_dict()}")
    print(f"Saved {mech_path}: shape={df_mech.shape}, alloys={df_mech['alloy'].value_counts().to_dict()}")
    for t in ["RD_pct", "hardness_HV", "YS_MPa", "UTS_MPa", "EL_pct", "E_GPa", "fatigue_life_cycles"]:
        print(f"  Dovgyy non-null {t}: {int(df_mech[t].notna().sum())}")


if __name__ == "__main__":
    main()
