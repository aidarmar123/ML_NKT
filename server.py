"""Локальный FastAPI-сервер для КоррАналитики поверх ML_NKT/src/predict.py."""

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
from src.predict import build_prediction_frame

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web" if (ROOT / "web" / "index.html").exists() else ROOT
DEFAULT_MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "artifacts" / "model.joblib"))

RECOMMENDATIONS: dict[str, str] = {
    "red": "Срочный осмотр НКТ / усиленное ингибирование",
    "yellow": "Дополнительная диагностика и контроль",
    "green": "Штатный режим эксплуатации",
}

FACTOR_RE = re.compile(r"^(.+?)\s*\(([+-]?\d+(?:\.\d+)?)\)$")

app = FastAPI(title="КоррАналитика API", version="1.0.0")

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
}


def load_model_artifact(path: Path = DEFAULT_MODEL_PATH) -> None:
    model_state["path"] = str(path)
    if not path.exists():
        model_state["loaded"] = False
        model_state["artifact"] = None
        model_state["error"] = f"Файл модели не найден: {path}"
        return
    try:
        artifact = joblib.load(path)
        model_state["artifact"] = artifact
        model_state["loaded"] = True
        model_state["error"] = None
    except Exception as exc:  # noqa: BLE001
        model_state["loaded"] = False
        model_state["artifact"] = None
        model_state["error"] = f"Ошибка загрузки модели: {exc}"


@app.on_event("startup")
def on_startup() -> None:
    load_model_artifact()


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


def to_float_series(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
        .replace({"": np.nan, "nan": np.nan, "None": np.nan, "—": np.nan, "-": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def read_uploaded_table(filename: str, content: bytes) -> pd.DataFrame:
    lower = filename.lower()
    if lower.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(content))

    # CSV: auto-detect UTF-8 / cp1251 and delimiter ';' vs ','
    text: str
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1251")

    first_line = text.splitlines()[0] if text.splitlines() else ""
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=True)


def preprocess_raw_dataframe(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Предобработка сырого Данные.xlsx / CSV в точном контракте ML_NKT."""
    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Если прислали кириллическую "Скважина" вместо латинской "Cкважина"
    if WELL not in df.columns and "Скважина" in df.columns:
        df[WELL] = df["Скважина"]

    if WELL in df.columns:
        wells = df[WELL].fillna("").astype(str).str.strip()
        wells = wells.where(wells != "", [f"row_{i}" for i in range(len(df))])
    else:
        wells = pd.Series([f"row_{i}" for i in range(len(df))], index=df.index, dtype=str)

    # Расчётный дебит воды, м3/сут = Дебит * Обводнённость / 100
    if WATER_FLOW not in df.columns:
        if FLOW in df.columns and WATER_CUT in df.columns:
            flow_num = to_float_series(df[FLOW])
            wc_num = to_float_series(df[WATER_CUT])
            df[WATER_FLOW] = flow_num * wc_num / 100.0
        else:
            df[WATER_FLOW] = np.nan

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"В файле отсутствуют обязательные столбцы модели: {missing}")

    feature_df = df.loc[:, list(FEATURES)].copy()
    for col in NUMERIC_FEATURES:
        feature_df[col] = to_float_series(feature_df[col])

    for col in CATEGORIES:
        feature_df[col] = (
            feature_df[col]
            .where(feature_df[col].notna(), np.nan)
            .apply(lambda v: np.nan if pd.isna(v) or str(v).strip() == "" else str(v).strip())
        )

    X = prepare_feature_frame(feature_df)

    # Справочные метаданные для отображения в интерфейсе (в X не попадают)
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
    return X, wells, meta


def run_inference(X: pd.DataFrame, wells: pd.Series, meta: pd.DataFrame) -> dict[str, Any]:
    if not model_state["loaded"] or model_state["artifact"] is None:
        raise HTTPException(
            status_code=503,
            detail=model_state["error"] or "Модель не загружена. Поместите model.joblib в artifacts/model.joblib.",
        )

    t0 = time.perf_counter()
    artifact = model_state["artifact"]
    threshold = float(artifact["threshold"])
    red_threshold = (
        float(artifact["red_threshold"])
        if artifact.get("red_threshold") is not None
        else threshold
    )

    pred_df = build_prediction_frame(
        X=X,
        wells=wells,
        estimator=artifact["estimator"],
        threshold=threshold,
        red_threshold=red_threshold,
    )

    records: list[dict[str, Any]] = []
    for idx, row in pred_df.iterrows():
        zone = str(row["risk_zone"])
        explanation = str(row["top_features_explanation"])
        m_depth = meta.at[idx, "depth"]
        m_rate = meta.at[idx, "rate"]
        m_fact = meta.at[idx, "fact_corrosion"]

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
                "pred_corrosion_rate_mm_yr": None,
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
        "count": len(records),
        "threshold": threshold,
        "red_threshold": red_threshold,
        "elapsed_ms": elapsed_ms,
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
        "threshold": float(artifact["threshold"]) if artifact else None,
        "red_threshold": (
            float(artifact["red_threshold"])
            if artifact and artifact.get("red_threshold") is not None
            else None
        ),
    }


@app.post("/reload-model")
def reload_model() -> dict[str, Any]:
    load_model_artifact()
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
        X, wells, meta = preprocess_raw_dataframe(df_raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Не удалось прочитать файл: {exc}") from exc

    return run_inference(X, wells, meta)


@app.post("/predict-row")
def predict_row(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        df_raw = pd.DataFrame([payload])
        X, wells, meta = preprocess_raw_dataframe(df_raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result = run_inference(X, wells, meta)
    return result["predictions"][0]


@app.get("/")
def serve_index() -> FileResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html не найден")
    return FileResponse(index_file)


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR)), name="web")
