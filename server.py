"""Локальный FastAPI-сервер для КоррАналитики поверх ML_NKT (классификация + регрессия + валидация таблиц)."""

from __future__ import annotations

import io
import os
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from scripts.prepare_classification import (
    CATEGORIES,
    FEATURES,
    FLOW,
    WATER_CUT,
    WATER_FLOW,
    WELL,
)
from src.data import NUMERIC_FEATURES, prepare_feature_frame
from src.physics import evaluate_physics_batch
from src.predict import build_prediction_frame

try:
    from scripts.prepare_regression import REG_CATS, REG_NUMERIC
    from src.regression.data import HIERARCHY_COLS, INPUT_COLUMNS_FULL, prepare_regression_frame
    from src.regression.predict import build_reg_prediction_frame

    REGRESSION_AVAILABLE = True
except ImportError:
    REGRESSION_AVAILABLE = False

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web" if (ROOT / "web" / "index.html").exists() else ROOT
DEFAULT_MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "artifacts" / "model.joblib"))
DEFAULT_REG_MODEL_PATH = Path(
    os.environ.get("REG_MODEL_PATH", ROOT / "artifacts" / "regression" / "model.joblib")
)

ALLOWED_EXTENSIONS = (".csv", ".xlsx", ".xls")
EMPTY_TOKENS = {"", "nan", "none", "null", "na", "n/a", "—", "-", "н/д"}

RECOMMENDATIONS: dict[str, str] = {
    "red": "Срочный осмотр НКТ / усиленное ингибирование",
    "yellow": "Дополнительная диагностика и контроль",
    "green": "Штатный режим эксплуатации",
}

FACTOR_RE = re.compile(r"^(.+?)\s*\(([+-]?\d+(?:\.\d+)?)\)$")

app = FastAPI(title="КоррАналитика API", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model_state: dict[str, Any] = {
    "loaded": False,
    "path": str(DEFAULT_MODEL_PATH),
    "artifact": None,
    "error": None,
    "reg_loaded": False,
    "reg_path": str(DEFAULT_REG_MODEL_PATH),
    "reg_artifact": None,
    "reg_error": None,
}


def load_model_artifacts(
    cls_path: Path = DEFAULT_MODEL_PATH,
    reg_path: Path = DEFAULT_REG_MODEL_PATH,
) -> None:
    # 1. Classification model
    model_state["path"] = str(cls_path)
    if not cls_path.exists():
        model_state["loaded"] = False
        model_state["artifact"] = None
        model_state["error"] = f"Файл модели классификации не найден: {cls_path}"
    else:
        try:
            model_state["artifact"] = joblib.load(cls_path)
            model_state["loaded"] = True
            model_state["error"] = None
        except Exception as exc:  # noqa: BLE001
            model_state["loaded"] = False
            model_state["artifact"] = None
            model_state["error"] = f"Ошибка загрузки классификатора: {exc}"

    # 2. Regression model (optional)
    model_state["reg_path"] = str(reg_path)
    if not REGRESSION_AVAILABLE:
        model_state["reg_loaded"] = False
        model_state["reg_artifact"] = None
        model_state["reg_error"] = "Модуль src/regression не найден в репозитории"
    elif not reg_path.exists():
        model_state["reg_loaded"] = False
        model_state["reg_artifact"] = None
        model_state["reg_error"] = f"Файл модели регрессии не найден: {reg_path}"
    else:
        try:
            model_state["reg_artifact"] = joblib.load(reg_path)
            model_state["reg_loaded"] = True
            model_state["reg_error"] = None
        except Exception as exc:  # noqa: BLE001
            model_state["reg_loaded"] = False
            model_state["reg_artifact"] = None
            model_state["reg_error"] = f"Ошибка загрузки регрессора: {exc}"


@app.on_event("startup")
def on_startup() -> None:
    load_model_artifacts()


def parse_top_factors(explanation: str) -> list[dict[str, Any]]:
    if not explanation:
        return []
    factors: list[dict[str, Any]] = []
    for part in str(explanation).split(";"):
        chunk = part.strip()
        if not chunk:
            continue
        match = FACTOR_RE.match(chunk)
        if match:
            factors.append(
                {
                    "feature": match.group(1).strip(),
                    "shap_value": float(match.group(2)),
                }
            )
        else:
            factors.append({"feature": chunk, "shap_value": None})
    return factors


def _clean_numeric_strings(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )


def validate_and_parse_numeric(
    series: pd.Series, col_name: str, errors: list[str]
) -> pd.Series:
    """Преобразовать числовой столбец и зафиксировать нечисловые значения (мусор)."""
    cleaned = _clean_numeric_strings(series)
    is_empty = series.isna() | cleaned.str.lower().isin(EMPTY_TOKENS)
    parsed = pd.to_numeric(cleaned.where(~is_empty, np.nan), errors="coerce")

    bad_mask = (~is_empty) & parsed.isna()
    if bad_mask.any():
        bad_indices = [int(i) + 2 for i in series.index[bad_mask][:3]]
        bad_vals = [str(v) for v in series[bad_mask].iloc[:3]]
        errors.append(
            f"Столбец «{col_name}»: некорректные числа в строках {bad_indices} (значения: {bad_vals})"
        )
    return parsed


def to_float_series(series: pd.Series) -> pd.Series:
    cleaned = _clean_numeric_strings(series)
    is_empty = series.isna() | cleaned.str.lower().isin(EMPTY_TOKENS)
    return pd.to_numeric(cleaned.where(~is_empty, np.nan), errors="coerce")


def read_uploaded_table(filename: str, content: bytes) -> pd.DataFrame:
    lower = filename.lower()
    if not lower.endswith(ALLOWED_EXTENSIONS):
        raise ValueError(
            f"Неподдерживаемый формат файла ({filename}). Допустимы: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    if lower.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(content))

    text: str
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1251")

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("CSV-файл пуст (нет заголовков и строк).")

    first_line = lines[0]
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=True)


def preprocess_raw_dataframe(
    df_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame | None, list[str], pd.DataFrame]:
    """Валидация таблицы по схеме data/ и подготовка матриц для классификации, регрессии и физического слоя."""
    errors: list[str] = []
    warnings: list[str] = []

    if df_raw is None or df_raw.empty:
        raise ValueError("Таблица не содержит строк с данными.")
    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Проверка на дубликаты колонок
    dup_cols = df.columns[df.columns.duplicated()].unique().tolist()
    if dup_cols:
        warnings.append(f"Обнаружены дублирующиеся столбцы (взяты первые): {dup_cols}")
        df = df.loc[:, ~df.columns.duplicated()]

    # Нормализация столбца скважины (латинская 'C' или кириллическая 'С')
    if WELL not in df.columns and "Скважина" in df.columns:
        df[WELL] = df["Скважина"]

    if WELL not in df.columns:
        warnings.append(
            f"Не найден столбец «{WELL}» — скважинам присвоены технические номера row_0..row_N."
        )
        wells = pd.Series([f"row_{i}" for i in range(len(df))], index=df.index, dtype=str)
    else:
        wells = df[WELL].fillna("").astype(str).str.strip()
        empty_wells = int((wells == "").sum())
        if empty_wells > 0:
            warnings.append(
                f"В {empty_wells} строках пустой идентификатор «{WELL}» (заменены на row_i)."
            )
            wells = wells.where(wells != "", [f"row_{i}" for i in range(len(df))])

    # Расчётный дебит воды, если его нет в сыром файле (как в scripts/prepare_classification.py)
    if WATER_FLOW not in df.columns:
        if FLOW in df.columns and WATER_CUT in df.columns:
            flow_s = validate_and_parse_numeric(df[FLOW], FLOW, errors)
            wc_s = validate_and_parse_numeric(df[WATER_CUT], WATER_CUT, errors)
            df[WATER_FLOW] = flow_s * wc_s / 100.0
        else:
            errors.append(
                f"Отсутствует столбец «{WATER_FLOW}» (и нет «{FLOW}» / «{WATER_CUT}» для его расчёта)."
            )

    # Проверка обязательных столбцов классификатора (схема data/classification/)
    missing_cls = [c for c in FEATURES if c not in df.columns]
    if missing_cls:
        errors.append(
            f"Отсутствуют обязательные столбцы для модели классификации ({len(missing_cls)} шт.): "
            + ", ".join(missing_cls)
        )

    if errors:
        raise ValueError("Ошибки валидации таблицы:\n• " + "\n• ".join(errors))

    # Валидация типов числовых признаков классификатора
    cls_df = df.loc[:, list(FEATURES)].copy()
    for col in NUMERIC_FEATURES:
        cls_df[col] = validate_and_parse_numeric(cls_df[col], col, errors)

    if errors:
        raise ValueError("Ошибки валидации числовых значений:\n• " + "\n• ".join(errors))

    for col in CATEGORIES:
        cls_df[col] = (
            cls_df[col]
            .where(cls_df[col].notna(), np.nan)
            .apply(lambda v: np.nan if pd.isna(v) or str(v).strip() == "" else str(v).strip())
        )
    X_cls = prepare_feature_frame(cls_df)

    # Опциональная матрица признаков для регрессии скорости коррозии (схема data/regression/)
    X_reg: pd.DataFrame | None = None
    if REGRESSION_AVAILABLE and model_state["reg_loaded"]:
        reg_missing = [c for c in INPUT_COLUMNS_FULL if c not in df.columns]
        if reg_missing:
            warnings.append(
                "Модель регрессии скорости пропущена — в таблице не хватает столбцов: "
                + ", ".join(reg_missing)
            )
        else:
            reg_errors: list[str] = []
            reg_df = df.loc[:, list(INPUT_COLUMNS_FULL)].copy()
            for col in REG_NUMERIC:
                reg_df[col] = validate_and_parse_numeric(reg_df[col], col, reg_errors)
            if reg_errors:
                warnings.append(
                    "Модель регрессии скорости пропущена из-за ошибок в числах: "
                    + "; ".join(reg_errors)
                )
            else:
                for col in (*HIERARCHY_COLS, *REG_CATS):
                    reg_df[col] = (
                        reg_df[col]
                        .where(reg_df[col].notna(), np.nan)
                        .apply(
                            lambda v: np.nan
                            if pd.isna(v) or str(v).strip() == ""
                            else str(v).strip()
                        )
                    )
                try:
                    X_reg = prepare_regression_frame(reg_df, require_hierarchy=True)
                except Exception as exc:  # noqa: BLE001
                    warnings.append(f"Модель регрессии скорости пропущена: {exc}")

    meta = pd.DataFrame(index=df.index)
    meta["field"] = (
        df["Месторождение"].fillna("—").astype(str).str.strip()
        if "Месторождение" in df.columns
        else "—"
    )
    meta["depth"] = (
        to_float_series(df["Глубина скважины, м"])
        if "Глубина скважины, м" in df.columns
        else np.nan
    )
    meta["rate"] = (
        to_float_series(df["Зафиксированная скорость коррозии, мм/год"])
        if "Зафиксированная скорость коррозии, мм/год" in df.columns
        else np.nan
    )
    meta["fact_corrosion"] = (
        to_float_series(df["Факты выявления коррозии НКТ на скважине"])
        if "Факты выявления коррозии НКТ на скважине" in df.columns
        else np.nan
    )
    return X_cls, wells, meta, X_reg, warnings, df


def run_inference(
    X_cls: pd.DataFrame,
    wells: pd.Series,
    meta: pd.DataFrame,
    X_reg: pd.DataFrame | None = None,
    warnings: list[str] | None = None,
    df_physics: pd.DataFrame | None = None,
) -> dict[str, Any]:
    if not model_state["loaded"] or model_state["artifact"] is None:
        raise HTTPException(
            status_code=503,
            detail=model_state["error"]
            or "Модель классификации не загружена. Поместите model.joblib в artifacts/model.joblib.",
        )

    warn_list = list(warnings or [])
    t0 = time.perf_counter()
    artifact = model_state["artifact"]
    threshold = float(artifact["threshold"])
    red_threshold = (
        float(artifact["red_threshold"])
        if artifact.get("red_threshold") is not None
        else threshold
    )

    pred_df = build_prediction_frame(
        X=X_cls,
        wells=wells,
        estimator=artifact["estimator"],
        threshold=threshold,
        red_threshold=red_threshold,
    )

    # Валидация регрессии: если модель работает — обращаемся, если нет или упала — оставляем пусто
    reg_df: pd.DataFrame | None = None
    if (
        REGRESSION_AVAILABLE
        and model_state["reg_loaded"]
        and model_state["reg_artifact"] is not None
        and X_reg is not None
    ):
        try:
            reg_df = build_reg_prediction_frame(
                X=X_reg,
                wells=wells,
                interval_estimator=model_state["reg_artifact"]["estimator"],
            )
        except Exception as exc:  # noqa: BLE001
            reg_df = None
            warn_list.append(f"Не удалось рассчитать скорость коррозии (регрессия): {exc}")

    physics_source = df_physics if df_physics is not None else X_cls
    physics_assessments = evaluate_physics_batch(
        df_raw=physics_source,
        probs=pred_df["prob_corrosion"],
        yellow_threshold=threshold,
        red_threshold=red_threshold,
        pred_rates=reg_df["pred_rate_mm_yr"] if reg_df is not None else None,
        pred_p90s=reg_df["pred_p90_mm_yr"] if reg_df is not None else None,
    )

    records: list[dict[str, Any]] = []
    for pos, (idx, row) in enumerate(pred_df.iterrows()):
        zone = str(row["risk_zone"])
        explanation = str(row["top_features_explanation"])
        m_depth = meta.at[idx, "depth"]
        m_rate = meta.at[idx, "rate"]
        m_fact = meta.at[idx, "fact_corrosion"]
        phys = physics_assessments[pos].to_dict()

        pred_rate = None
        pred_p10 = None
        pred_p90 = None
        pred_regime = None
        rate_expl = ""
        if reg_df is not None:
            pred_rate = float(reg_df.at[idx, "pred_rate_mm_yr"])
            pred_p10 = float(reg_df.at[idx, "pred_p10_mm_yr"])
            pred_p90 = float(reg_df.at[idx, "pred_p90_mm_yr"])
            pred_regime = str(reg_df.at[idx, "prediction_regime"])
            rate_expl = str(reg_df.at[idx, "explanation"])

        records.append(
            {
                "row_index": int(row["row_index"]),
                WELL: str(row[WELL]),
                "prob_corrosion": float(row["prob_corrosion"]),
                "pred_label": int(row["pred_label"]),
                "threshold": threshold,
                "red_threshold": red_threshold,
                "risk_rank": int(row["risk_rank"]),
                "risk_zone": zone,
                "recommendation": RECOMMENDATIONS.get(zone, "Требуется оценка специалиста"),
                "top_features_explanation": explanation,
                "top_factors": parse_top_factors(explanation),
                # Физический RBI-слой (PoF-модификаторы, CoF, P0 Safety Overrides)
                **phys,
                # Прогноз скорости коррозии (None если модель регрессии неактивна)
                "pred_rate_mm_yr": pred_rate,
                "pred_p10_mm_yr": pred_p10,
                "pred_p90_mm_yr": pred_p90,
                "prediction_regime": pred_regime,
                "rate_explanation": rate_expl,
                # Справочные поля из исходного файла
                "field": str(meta.at[idx, "field"]) or "—",
                "depth": None if pd.isna(m_depth) else float(m_depth),
                "rate": None if pd.isna(m_rate) else float(m_rate),
                "fact_corrosion": None if pd.isna(m_fact) else int(m_fact),
            }
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "model_loaded": True,
        "reg_model_loaded": reg_df is not None,
        "count": len(records),
        "threshold": threshold,
        "red_threshold": red_threshold,
        "elapsed_ms": elapsed_ms,
        "warnings": warn_list,
        "predictions": records,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    artifact = model_state["artifact"]
    return {
        "status": "ok",
        "model_loaded": model_state["loaded"],
        "model_path": model_state["path"],
        "error": model_state["error"],
        "reg_model_loaded": model_state["reg_loaded"],
        "reg_model_path": model_state["reg_path"],
        "reg_error": model_state["reg_error"],
        "threshold": float(artifact["threshold"]) if artifact else None,
        "red_threshold": (
            float(artifact["red_threshold"])
            if artifact and artifact.get("red_threshold") is not None
            else None
        ),
    }


@app.post("/reload-model")
def reload_model() -> dict[str, Any]:
    load_model_artifacts()
    return health()


@app.post("/predict")
async def predict_file(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Файл не передан")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Передан пустой файл")
    try:
        df_raw = read_uploaded_table(file.filename, content)
        X_cls, wells, meta, X_reg, warnings, df_phys = preprocess_raw_dataframe(df_raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Не удалось прочитать файл: {exc}") from exc

    return run_inference(X_cls, wells, meta, X_reg, warnings=warnings, df_physics=df_phys)


@app.post("/predict-row")
def predict_row(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        df_raw = pd.DataFrame([payload])
        X_cls, wells, meta, X_reg, warnings, df_phys = preprocess_raw_dataframe(df_raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result = run_inference(X_cls, wells, meta, X_reg, warnings=warnings, df_physics=df_phys)
    return result["predictions"][0]


@app.get("/")
def serve_index() -> FileResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html не найден")
    return FileResponse(index_file)


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR)), name="web")
