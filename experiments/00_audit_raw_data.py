"""STAGE 0: Read-only audit of raw LPBF Excel workbooks."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import yaml


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_stat(series: pd.Series) -> dict[str, Any]:
    num = pd.to_numeric(series, errors="coerce")
    n_non_null = int(series.notna().sum())
    n_numeric = int(num.notna().sum())
    info: dict[str, Any] = {
        "n_total": int(len(series)),
        "n_non_null": n_non_null,
        "n_missing": int(len(series) - n_non_null),
        "missing_pct": round(100.0 * (len(series) - n_non_null) / max(len(series), 1), 2),
        "n_numeric_coerced": n_numeric,
        "n_non_numeric_strings": int(n_non_null - n_numeric),
        "n_unique": int(series.dropna().nunique()),
    }
    if n_numeric > 0:
        info["min"] = float(np.nanmin(num))
        info["median"] = float(np.nanmedian(num))
        info["max"] = float(np.nanmax(num))
    else:
        info["min"] = info["median"] = info["max"] = None
    return info


def audit_barrionuevo(path: Path) -> dict[str, Any]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet_names = wb.sheetnames
    sheet_dims = {s: {"max_row": wb[s].max_row, "max_col": wb[s].max_column} for s in sheet_names}
    wb.close()

    df = pd.read_excel(path, sheet_name="data", engine="openpyxl")
    columns_audit = {}
    for col in df.columns:
        columns_audit[str(col)] = {
            "dtype": str(df[col].dtype),
            **safe_stat(df[col]),
        }

    material_counts = {str(k): int(v) for k, v in df["Material"].value_counts(dropna=False).items()}
    return {
        "file": str(path),
        "filename": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "sheets": sheet_names,
        "sheet_dimensions": sheet_dims,
        "primary_sheet": "data",
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "columns": [str(c) for c in df.columns],
        "column_audit": columns_audit,
        "material_counts": material_counts,
        "n_unique_doi": int(df["DOI"].dropna().astype(str).str.strip().nunique()) if "DOI" in df.columns else 0,
    }


def audit_dovgyy(path: Path) -> dict[str, Any]:
    wb = openpyxl.load_workbook(path, data_only=True)
    sheet_names = wb.sheetnames
    ws = wb["Sheet1"]
    merged_ranges = [str(r) for r in ws.merged_cells.ranges]
    max_row, max_col = ws.max_row, ws.max_column

    # Extract two-row header verbatim
    row1 = [ws.cell(1, c).value for c in range(1, max_col + 1)]
    row2 = [ws.cell(2, c).value for c in range(1, max_col + 1)]

    # Forward-fill group headers for disambiguation
    grp = []
    current = None
    for v in row1:
        if v is not None and str(v).strip() != "":
            current = str(v).strip()
        grp.append(current or "Ungrouped")

    headers = []
    raw_headers = []
    seen: dict[str, int] = {}
    for idx, (g, h) in enumerate(zip(grp, row2), start=1):
        h_clean = "" if h is None else str(h).replace("\n", " ").strip()
        raw_headers.append({"col_idx": idx, "group": g, "raw_name": h_clean})
        label = f"{g} :: {h_clean}" if h_clean else f"{g} :: _EMPTY_{idx}"
        if label in seen:
            seen[label] += 1
            label = f"{label} ({seen[label]})"
        else:
            seen[label] = 1
        headers.append(label)

    # Read data rows (row 3 onward), stopping only at trailing completely empty rows
    data_rows = []
    for r in range(3, max_row + 1):
        vals = [ws.cell(r, c).value for c in range(1, max_col + 1)]
        if any(v is not None for v in vals):
            data_rows.append(vals)
    wb.close()

    df = pd.DataFrame(data_rows, columns=headers)
    # Trim trailing completely empty columns (e.g., AY if empty)
    non_empty_cols = [c for c in df.columns if df[c].notna().any()]

    columns_audit = {}
    for col in headers:
        columns_audit[col] = {
            "dtype": str(df[col].dtype),
            **safe_stat(df[col]),
        }

    mat_col = next((c for c in df.columns if c.endswith(":: Material")), None)
    material_counts = {str(k): int(v) for k, v in df[mat_col].value_counts(dropna=False).items()} if mat_col else {}

    # Detect non-numeric anomalies in Density/Consolidation (%)
    dens_col = next((c for c in df.columns if "Density/Consolidation" in c), None)
    non_num_density = []
    if dens_col:
        for val in df[dens_col].dropna().unique():
            try:
                float(val)
            except (ValueError, TypeError):
                non_num_density.append(str(val))

    return {
        "file": str(path),
        "filename": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "sheets": sheet_names,
        "sheet_dimensions": {"Sheet1": {"max_row": max_row, "max_col": max_col}},
        "primary_sheet": "Sheet1",
        "header_rows": 2,
        "n_merged_ranges": len(merged_ranges),
        "merged_ranges_sample": merged_ranges[:25],
        "n_rows": int(len(df)),
        "n_cols_total": int(len(headers)),
        "n_cols_non_empty": int(len(non_empty_cols)),
        "raw_headers": raw_headers,
        "columns": headers,
        "column_audit": columns_audit,
        "material_counts": material_counts,
        "non_numeric_density_tokens": sorted(non_num_density)[:30],
    }


def render_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# Raw Data Schema Audit Report",
        "",
        f"Generated (UTC): `{audit['generated_utc']}`",
        "",
        "## 1. File Integrity (SHA-256)",
        "",
        "| Dataset | Filename | Size (bytes) | SHA-256 | Sheets | Rows | Cols |",
        "|---|---|---:|---|---|---:|---:|",
    ]
    for key, info in audit["workbooks"].items():
        n_cols = info.get("n_cols", info.get("n_cols_non_empty"))
        lines.append(
            f"| {key} | `{info['filename']}` | {info['size_bytes']:,} | `{info['sha256']}` | "
            f"{', '.join(info['sheets'])} | {info['n_rows']:,} | {n_cols} |"
        )

    for key, info in audit["workbooks"].items():
        lines.extend(["", f"## 2. Workbook: `{info['filename']}` ({key})", ""])
        lines.append("### Material Label Counts")
        lines.append("")
        lines.append("| Raw Material Label | Count |")
        lines.append("|---|---:|")
        for m, cnt in info["material_counts"].items():
            lines.append(f"| `{m}` | {cnt} |")

        if "n_unique_doi" in info:
            lines.append(f"\nUnique non-null DOI strings: **{info['n_unique_doi']}**")
        if "non_numeric_density_tokens" in info:
            lines.append(f"\nNon-numeric density tokens detected: `{info['non_numeric_density_tokens']}`")
            lines.append(f"Merged cell ranges count: **{info['n_merged_ranges']}**")

        lines.extend([
            "",
            "### Column Audit",
            "",
            "| Column | Dtype | Non-null | Missing (%) | Numeric | Non-numeric str | Unique | Min | Median | Max |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for col, st in info["column_audit"].items():
            mn = f"{st['min']:.4g}" if st["min"] is not None else "-"
            md = f"{st['median']:.4g}" if st["median"] is not None else "-"
            mx = f"{st['max']:.4g}" if st["max"] is not None else "-"
            col_esc = col.replace("|", "\\|")
            lines.append(
                f"| `{col_esc}` | {st['dtype']} | {st['n_non_null']} | {st['missing_pct']:.2f} | "
                f"{st['n_numeric_coerced']} | {st['n_non_numeric_strings']} | {st['n_unique']} | {mn} | {md} | {mx} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    out_dir = Path(cfg["paths"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    density_path = Path(cfg["paths"]["density_raw"])
    mech_path = Path(cfg["paths"]["mechanical_raw"])
    assert density_path.exists(), f"Missing raw file: {density_path}"
    assert mech_path.exists(), f"Missing raw file: {mech_path}"

    audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "workbooks": {
            "barrionuevo_2025": audit_barrionuevo(density_path),
            "dovgyy_2022": audit_dovgyy(mech_path),
        },
    }

    json_path = out_dir / "schema_audit.json"
    md_path = out_dir / "schema_audit.md"
    json_path.write_text(json.dumps(audit, indent=2))
    md_path.write_text(render_markdown(audit))

    print(f"Wrote {json_path} ({json_path.stat().st_size} bytes)")
    print(f"Wrote {md_path} ({md_path.stat().st_size} bytes)")
    for k, w in audit["workbooks"].items():
        print(f"\n[{k}] {w['filename']}: sha256={w['sha256'][:16]}..., rows={w['n_rows']}, materials={w['material_counts']}")


if __name__ == "__main__":
    main()
