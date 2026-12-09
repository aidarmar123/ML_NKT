"""Data loading, schema contract validation, and anti-leakage guards for regression."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from scripts.prepare_regression import (
    DO,
    FIELD,
    NNO_COL,
    PARTS,
    PLAST,
    REG_CATS,
    REG_COLUMNS,
    REG_CORE_8,
    REG_EXTRA_NUM,
    REG_FEATURES,
    REG_NUMERIC,
    REG_TARGET,
    ROOT,
    WALL_COL,
    WELL,
)

# Exact column symbols derived from scripts.prepare_regression (zero manual string duplication).
WC, FLOW, TEMP, PH, CO2, CL, HCO3, CA = REG_CORE_8
MG, NA_K, SO4, CO3, P_WH, P_RES, CO2_MOL, WELL_DEPTH, PUMP_DEPTH, WATER_DENS = REG_EXTRA_NUM
ESP_MODE = REG_CATS[0]
HIERARCHY_COLS: tuple[str, ...] = (DO, FIELD, PLAST)
INPUT_COLUMNS_FULL: tuple[str, ...] = (*HIERARCHY_COLS, *REG_FEATURES)
MISSING_CATEGORY = "__MISSING__"

# Strictly forbidden columns that must NEVER enter regression feature matrices (TZ_regression Section 3).
FORBIDDEN_REGRESSION_COLUMNS: frozenset[str] = frozenset(
    {
        WELL,
        REG_TARGET,
        WALL_COL,
        NNO_COL,
        "Диаметр НКТ",
        "Факты выявления коррозии НКТ на скважине",
        "Тип повреждения",
        "Степень достоверности данных по повреждениям",
        "Группа прочности поврежденной НКТ",
        "Отказы за весь период, кол-во",
        "Глубина перфорации, м",
        "марка стали",
        "H2S, мг/л",
        "H2S, % мол.",
        "Feобщ",
        "Общая минерализация, мг/л",
        "Cреднее значение КВЧ, мг/л",
        "Газовый фактор м3/т",
        "№",
        "Куст",
    }
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_no_forbidden_regression_columns(
    df: pd.DataFrame,
    allow_hierarchy: bool = True,
) -> None:
    """Reject any formula, diameter, post-diagnostic, or excluded leakage columns."""
    leaked = sorted(FORBIDDEN_REGRESSION_COLUMNS & set(df.columns))
    if leaked:
        raise ValueError(f"Forbidden/leakage columns detected in regression input: {leaked}")
    if not allow_hierarchy:
        hier = sorted(set(HIERARCHY_COLS) & set(df.columns))
        if hier:
            raise ValueError(f"Hierarchy columns forbidden in Track A (env-only): {hier}")


def prepare_regression_frame(df: pd.DataFrame, require_hierarchy: bool = True) -> pd.DataFrame:
    """Validate and normalize [DO, FIELD, *REG_FEATURES] DataFrame."""
    assert_no_forbidden_regression_columns(df, allow_hierarchy=True)
    required = list(INPUT_COLUMNS_FULL) if require_hierarchy else list(REG_FEATURES)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required regression columns: {missing}")

    cols = [c for c in INPUT_COLUMNS_FULL if c in df.columns]
    out = df.loc[:, cols].copy()
    for col in REG_NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="raise").astype(float)
    for col in (*[c for c in HIERARCHY_COLS if c in out.columns], *REG_CATS):
        out[col] = out[col].where(out[col].notna(), MISSING_CATEGORY).astype(str).str.strip()
    return out


def load_regression_split(
    part: str,
    data_dir: Path | str = ROOT / "data",
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load train/validation/test from data/regression with strict schema checks."""
    if part not in PARTS:
        raise ValueError(f"Unknown split '{part}', expected one of {PARTS}")
    path = Path(data_dir) / "regression" / f"{part}.csv"
    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={WELL: str, DO: str, FIELD: str, PLAST: str, **{c: str for c in REG_CATS}},
        keep_default_na=True,
    )
    if tuple(df.columns) != REG_COLUMNS:
        raise ValueError(
            f"{part}: schema mismatch.\nExpected: {REG_COLUMNS}\nGot: {tuple(df.columns)}"
        )
    if df[WELL].isna().any() or (df[WELL].str.strip() == "").any():
        raise ValueError(f"{part}: empty well identifier found")
    y = pd.to_numeric(df[REG_TARGET], errors="raise").astype(float)
    if not (y.notna().all() and (y > 0).all()):
        raise ValueError(f"{part}: target contains non-positive or missing values")
    groups = df[WELL].astype(str)
    X = prepare_regression_frame(df.loc[:, list(INPUT_COLUMNS_FULL)], require_hierarchy=True)
    return X, y, groups


def load_regression_inference_csv(path: Path | str) -> tuple[pd.DataFrame, pd.Series]:
    """Load external CSV in data/regression format (REG_TARGET optional/ignored)."""
    df = pd.read_csv(
        Path(path),
        encoding="utf-8-sig",
        dtype={WELL: str, DO: str, FIELD: str, PLAST: str, **{c: str for c in REG_CATS}},
        keep_default_na=True,
    )
    if WELL in df.columns:
        wells = df[WELL].fillna("").astype(str)
    else:
        wells = pd.Series([f"row_{i}" for i in range(len(df))], index=df.index, dtype=str)
    keep_cols = [c for c in INPUT_COLUMNS_FULL if c in df.columns]
    X = prepare_regression_frame(df.loc[:, keep_cols], require_hierarchy=True)
    return X, wells


def compute_regression_hashes(
    data_dir: Path | str = ROOT / "data",
    parts: tuple[str, ...] = PARTS,
) -> dict[str, str]:
    base = Path(data_dir) / "regression"
    return {f"data/regression/{p}.csv": file_sha256(base / f"{p}.csv") for p in parts}
