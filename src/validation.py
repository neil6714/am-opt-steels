"""STAGE 3a: Leakage-free cross-validation splitters and preprocessing."""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.featurization import DESCRIPTOR_COLS


def get_feature_tiers(dataset: str = "density") -> dict[str, dict[str, list[str]]]:
    """Define the 4-tier feature ablation sets (no alloy one-hot in any tier)."""
    if dataset == "density":
        return {
            "A_VED_only": {"num": ["VED_J_mm3"], "cat": []},
            "B_Process": {"num": ["P_W", "v_mm_s", "h_mm", "l_mm"], "cat": []},
            "C_Process_Comp": {
                "num": ["P_W", "v_mm_s", "h_mm", "l_mm"] + DESCRIPTOR_COLS,
                "cat": [],
            },
            "D_Process_Comp_Context": {
                "num": ["P_W", "v_mm_s", "h_mm", "l_mm", "spot_size_mm", "geometric_factor", "d50_um"] + DESCRIPTOR_COLS,
                "cat": ["density_method", "atmosphere", "printed_geom"],
            },
        }
    return {
        "A_VED_only": {"num": ["VED_J_mm3"], "cat": []},
        "B_Process": {"num": ["P_W", "v_mm_s", "h_mm", "l_mm"], "cat": []},
        "C_Process_Comp": {
            "num": ["P_W", "v_mm_s", "h_mm", "l_mm"] + DESCRIPTOR_COLS,
            "cat": [],
        },
        "D_Process_Comp_Context": {
            "num": ["P_W", "v_mm_s", "h_mm", "l_mm", "spot_size_mm", "build_plate_temp_C", "test_temp_C"] + DESCRIPTOR_COLS,
            "cat": ["heat_treated", "build_direction", "scan_strategy"],
        },
    }


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Create unfitted ColumnTransformer to be fitted strictly inside each CV train fold."""
    transformers = [
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_cols),
    ]
    if cat_cols:
        transformers.append(
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), cat_cols)
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def iter_cv_splits(
    df: pd.DataFrame,
    scheme: str,
    n_splits: int = 5,
    seed: int = 42,
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield (fold_label, train_idx, test_idx) with strict grouping checks."""
    idx = np.arange(len(df))
    if scheme == "kfold":
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(kf.split(idx)):
            yield f"fold_{k}", tr, te
    elif scheme == "group_study":
        groups = df["study_id"].to_numpy()
        n_groups = len(np.unique(groups))
        actual_splits = min(n_splits, n_groups)
        gkf = GroupKFold(n_splits=actual_splits)
        for k, (tr, te) in enumerate(gkf.split(idx, groups=groups)):
            assert len(set(groups[tr]).intersection(set(groups[te]))) == 0, "Study group leakage detected!"
            yield f"gfold_{k}", tr, te
    elif scheme == "loao":
        groups = df["alloy"].to_numpy()
        logo = LeaveOneGroupOut()
        for tr, te in logo.split(idx, groups=groups):
            held = str(np.unique(groups[te])[0])
            assert held not in set(groups[tr]), "Alloy leakage detected!"
            yield f"loao_{held}", tr, te
    else:
        raise ValueError(f"Unknown CV scheme: {scheme}")
