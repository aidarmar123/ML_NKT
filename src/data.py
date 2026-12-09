"""Data loading, schema contract validation, and anti-leakage checks."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from scripts.prepare_classification import (
    CATEGORIES,
    CO2_MOL,
    CONDITIONS,
    FEATURES,
    FLOW,
    IONS,
    PARTS,
    PH,
    ROOT,
    TARGET,
    WATER_CUT,
    WATER_FLOW,
    WELL,
)

# Extract exact column names directly from scripts.prepare_classification
# (avoids Latin/Cyrillic homoglyph typos in raw headers).
CA, MG, NA_K, CL, SO4, HCO3, CO3 = IONS
TEMP, P_WH, P_RES, CO2 = CONDITIONS[4:8]
ESP_MODE, TUBING_DIAM = CATEGORIES
NUMERIC_FEATURES: tuple[str, ...] = tuple(c for c in FEATURES if c not in CATEGORIES)
EXPECTED_COLUMNS: tuple[str, ...] = (WELL, *FEATURES, TARGET)

# Post-diagnostic, identifier, and excluded columns that must NEVER enter X.
FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        WELL,
        TARGET,
        "№",
        "ДО",
        "Месторождение",
        "Куст",
        "Пласт",
        "Группа прочности поврежденной НКТ",
        "Тип повреждения",
        "Степень достоверности данных по повреждениям",
        "Отказы за весь период, кол-во",
        "Зафиксированная скорость коррозии, мм/год",
        "Глубина перфорации, м",
        "Feобщ",
        "Общая минерализация, мг/л",
        "Cреднее значение КВЧ, мг/л",
    }
)

META_COLUMNS: tuple[str, ...] = ("ДО", "Месторождение", "Пласт", WELL, TARGET)
MISSING_CATEGORY = "__MISSING__"


def file_sha256(path: Path) -> str:
    """Return hex SHA-256 checksum for reproducibility logging."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_no_forbidden_columns(df: pd.DataFrame) -> None:
    """Raise ValueError if any forbidden or leakage column is present in feature matrix."""
    leaked = sorted(FORBIDDEN_COLUMNS & set(df.columns))
    if leaked:
        raise ValueError(f"Forbidden/leakage columns detected in feature matrix: {leaked}")


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the 17-column input feature matrix X."""
    assert_no_forbidden_columns(df)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    X = df.loc[:, list(FEATURES)].copy()
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="raise").astype(float)
    for col in CATEGORIES:
        X[col] = X[col].where(X[col].notna(), MISSING_CATEGORY).astype(str)
    return X


def load_classification_split(
    part: str,
    data_dir: Path | str = ROOT / "data",
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load train/validation/test from data/classification with strict schema checks."""
    if part not in PARTS:
        raise ValueError(f"Unknown split '{part}', expected one of {PARTS}")
    path = Path(data_dir) / "classification" / f"{part}.csv"
    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={WELL: str, **{c: str for c in CATEGORIES}},
        keep_default_na=True,
    )
    if tuple(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"{part}: schema mismatch.\nExpected: {EXPECTED_COLUMNS}\nGot: {tuple(df.columns)}"
        )
    if df[WELL].isna().any() or (df[WELL].str.strip() == "").any():
        raise ValueError(f"{part}: empty well identifier found")
    y = pd.to_numeric(df[TARGET], errors="raise").astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(f"{part}: target contains non-binary values {sorted(y.unique())}")
    groups = df[WELL].astype(str)
    X = prepare_feature_frame(df.loc[:, list(FEATURES)])
    return X, y, groups


def load_splits_meta(
    part: str,
    data_dir: Path | str = ROOT / "data",
) -> pd.DataFrame:
    """Load ONLY audit metadata (DO, Field, Formation, Well, Target) aligned row-by-row."""
    if part not in PARTS:
        raise ValueError(f"Unknown split '{part}', expected one of {PARTS}")
    base = Path(data_dir)
    cls_df = pd.read_csv(
        base / "classification" / f"{part}.csv",
        encoding="utf-8-sig",
        usecols=[WELL, TARGET],
        dtype={WELL: str},
    )
    sp_df = pd.read_csv(
        base / "splits" / f"{part}.csv",
        encoding="utf-8-sig",
        usecols=list(META_COLUMNS),
        dtype={WELL: str, "ДО": str, "Месторождение": str, "Пласт": str},
    )
    if len(cls_df) != len(sp_df):
        raise ValueError(f"{part}: row count mismatch between classification and splits")
    if not cls_df[WELL].equals(sp_df[WELL]):
        raise ValueError(f"{part}: well alignment mismatch between classification and splits")
    if not cls_df[TARGET].astype(int).equals(sp_df[TARGET].astype(int)):
        raise ValueError(f"{part}: target alignment mismatch between classification and splits")
    return sp_df


def load_inference_csv(path: Path | str) -> tuple[pd.DataFrame, pd.Series]:
    """Load an external CSV in data/classification format (TARGET optional/ignored)."""
    df = pd.read_csv(
        Path(path),
        encoding="utf-8-sig",
        dtype={WELL: str, **{c: str for c in CATEGORIES}},
        keep_default_na=True,
    )
    if WELL in df.columns:
        wells = df[WELL].fillna("").astype(str)
    else:
        wells = pd.Series([f"row_{i}" for i in range(len(df))], index=df.index, dtype=str)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required feature columns: {missing}")
    X = prepare_feature_frame(df.loc[:, list(FEATURES)])
    return X, wells


def compute_data_hashes(
    data_dir: Path | str = ROOT / "data",
    parts: tuple[str, ...] = PARTS,
) -> dict[str, str]:
    """Compute SHA-256 hashes for specified classification split files."""
    base = Path(data_dir) / "classification"
    return {f"data/classification/{p}.csv": file_sha256(base / f"{p}.csv") for p in parts}
