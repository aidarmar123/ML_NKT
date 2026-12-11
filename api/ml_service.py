"""ML inference service: v5 classification + regression + 4-level RBI physics + similar wells."""

from __future__ import annotations

import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from api.similarity import SIMILARITY_THRESHOLD, similar_well_index
from scripts.prepare_classification import (
    CATEGORIES,
    FEATURES,
    FLOW,
    WATER_CUT,
    WATER_FLOW,
    WELL,
)
from src.data import CL, NUMERIC_FEATURES, PH, TEMP, prepare_feature_frame
from src.predict import build_prediction_frame

try:
    from src.physics import evaluate_physics_batch
    PHYSICS_AVAILABLE = True
except ImportError:
    PHYSICS_AVAILABLE = False

try:
    from scripts.prepare_regression import REG_CATS, REG_NUMERIC
    from src.regression.data import HIERARCHY_COLS, INPUT_COLUMNS_FULL, prepare_regression_frame
    from src.regression.predict import build_reg_prediction_frame

    REGRESSION_AVAILABLE = True
except ImportError:
    REGRESSION_AVAILABLE = False

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "artifacts" / "model.joblib"))
DEFAULT_REG_MODEL_PATH = Path(
    os.environ.get("REG_MODEL_PATH", ROOT / "artifacts" / "regression" / "model.joblib")
)

ALLOWED_EXTENSIONS = (".csv", ".xlsx", ".xls")
EMPTY_TOKENS = {"", "nan", "none", "null", "na", "n/a", "—", "-", "н/д"}

# 4-level priority / risk index (Gazpromneft-NTC section 7.2)
PRIORITY_LEVELS: dict[str, dict[str, Any]] = {
    "critical": {
        "order": 4,
        "label_ru": "Критический",
        "priority_ru": "Первоочередная проверка (1-й приоритет)",
        "interpretation": "Требуется первоочередное внимание",
        "recommendation": "Первоочередной осмотр НКТ, проверка программы ингибирования и герметичности.",
    },
    "high": {
        "order": 3,
        "label_ru": "Высокий",
        "priority_ru": "Внеочередная проверка (2-й приоритет)",
        "interpretation": "Повышенный риск, необходима проверка",
        "recommendation": "Необходима дополнительная диагностика НКТ и усиленный контроль ингибирования.",
    },
    "medium": {
        "order": 2,
        "label_ru": "Средний",
        "priority_ru": "Плановое наблюдение (3-й приоритет)",
        "interpretation": "Требуется наблюдение",
        "recommendation": "Усиленный мониторинг параметров среды и плановая диагностика при очередном КРС.",
    },
    "low": {
        "order": 1,
        "label_ru": "Низкий",
        "priority_ru": "Штатный контроль (4-й приоритет)",
        "interpretation": "Относительно низкий прогнозируемый риск",
        "recommendation": "Штатный режим эксплуатации и плановый контроль по регламенту.",
    },
}

_RBI_TO_LEVEL: dict[str, str] = {
    "critical": "critical",
    "red": "high",
    "yellow": "medium",
    "green": "low",
}

FACTOR_RE = re.compile(r"^(.+?)\s*\(([+-]?\d+(?:\.\d+)?)\)$")

model_state: dict[str, Any] = {
    "loaded": False,
    "path": str(DEFAULT_MODEL_PATH),
    "artifact": None,
    "error": None,
    "cls_metrics": {},
    "reg_loaded": False,
    "reg_path": str(DEFAULT_REG_MODEL_PATH),
    "reg_artifact": None,
    "reg_error": None,
    "reg_metrics": {},
}


def _safe_float(val: Any) -> float | None:
    try:
        num = float(val)
        return num if np.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _extract_cls_metrics(model_path: Path) -> dict[str, Any]:
    metrics_file = model_path.parent / "metrics.json"
    if not metrics_file.exists():
        return {}
    try:
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}

    winner = data.get("winner") or {}
    model_label = winner.get("label") or winner.get("family") or ""
    ops = winner.get("operating_points") or {}
    crit_thr = _safe_float((ops.get("top_15") or {}).get("threshold"))
    fold_summary = (data.get("level2") or {}).get("winner_fold_summary") or []

    # 1. Priority: closed Level 3 test metrics
    l3_primary = (data.get("level3_test") or {}).get("primary_train_only") or {}
    l3_prob = l3_primary.get("prob_metrics") or {}
    l3_thr = l3_primary.get("threshold_metrics") or {}
    if l3_prob and _safe_float(l3_prob.get("ap")) is not None:
        tp = int(l3_thr.get("tp", 0))
        fp = int(l3_thr.get("fp", 0))
        fn = int(l3_thr.get("fn", 0))
        tn = int(l3_thr.get("tn", 0))
        spec = _safe_float(l3_thr.get("specificity"))
        if spec is None and (tn + fp) > 0:
            spec = float(tn / (tn + fp))
        npv = _safe_float(l3_thr.get("npv"))
        if npv is None and (tn + fn) > 0:
            npv = float(tn / (tn + fn))
        return {
            "pr_auc": _safe_float(l3_prob.get("ap")),
            "roc_auc": _safe_float(l3_prob.get("roc_auc")),
            "brier": _safe_float(l3_prob.get("brier")),
            "f1": _safe_float(l3_thr.get("f1")),
            "recall": _safe_float(l3_thr.get("recall")),
            "precision": _safe_float(l3_thr.get("precision")),
            "specificity": spec,
            "npv": npv,
            "f2": _safe_float(l3_thr.get("f2")),
            "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "critical_threshold": crit_thr,
            "fold_summary": fold_summary,
            "source": "test",
            "model_label": model_label,
        }

    # 2. Fallback: Level 2 validation metrics for winner
    finalists = (data.get("level2") or {}).get("finalists") or {}
    winner_fin = None
    for fin in finalists.values():
        if isinstance(fin, dict) and fin.get("label") == model_label:
            winner_fin = fin
            break

    if isinstance(winner_fin, dict):
        val_m = winner_fin.get("chosen_val") or winner_fin.get("cal_val") or winner_fin.get("raw_val") or {}
        mode = winner.get("primary_threshold_mode", "oof_mean_fold_f1")
        op_m = (winner_fin.get("operating_points") or {}).get(mode) or {}
        if _safe_float(val_m.get("ap")) is not None:
            return {
                "pr_auc": _safe_float(val_m.get("ap")),
                "roc_auc": _safe_float(val_m.get("roc_auc")),
                "brier": _safe_float(val_m.get("brier")),
                "f1": _safe_float(op_m.get("f1")),
                "recall": _safe_float(op_m.get("recall")),
                "precision": _safe_float(op_m.get("precision")),
                "specificity": _safe_float(op_m.get("specificity")),
                "npv": _safe_float(op_m.get("npv")),
                "f2": _safe_float(op_m.get("f2")),
                "critical_threshold": crit_thr,
                "fold_summary": fold_summary,
                "source": "validation",
                "model_label": model_label,
            }

    return {"model_label": model_label, "critical_threshold": crit_thr} if model_label else {}


def _extract_reg_metrics(model_path: Path) -> dict[str, Any]:
    metrics_file = model_path.parent / "metrics.json"
    if not metrics_file.exists():
        return {}
    try:
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}

    winner = data.get("winner") or {}
    model_label = winner.get("label") or winner.get("family") or ""

    l3_m = ((data.get("level3_test") or {}).get("primary_train_only", {}).get("metrics", {}))
    if l3_m and _safe_float(l3_m.get("r2")) is not None:
        return {
            "r2": _safe_float(l3_m.get("r2")),
            "r2_log": _safe_float(l3_m.get("r2_log")),
            "mae": _safe_float(l3_m.get("mae")),
            "medae": _safe_float(l3_m.get("medae")),
            "source": "test",
            "model_label": model_label,
        }

    val_m = winner.get("val") or {}
    if _safe_float(val_m.get("r2")) is not None:
        return {
            "r2": _safe_float(val_m.get("r2")),
            "r2_log": _safe_float(val_m.get("r2_log")),
            "mae": _safe_float(val_m.get("mae")),
            "medae": _safe_float(val_m.get("medae")),
            "source": "validation",
            "model_label": model_label,
        }

    return {"model_label": model_label} if model_label else {}


def _get_critical_threshold(artifact: dict[str, Any] | None, red_threshold: float) -> float:
    if artifact:
        ops = artifact.get("operating_points") or {}
        t15 = _safe_float((ops.get("top_15") or {}).get("threshold"))
        if t15 is not None and t15 >= red_threshold:
            return float(t15)
    return float(min(0.95, max(red_threshold + 0.12, 0.52)))


def load_model_artifacts(
    cls_path: Path = DEFAULT_MODEL_PATH,
    reg_path: Path = DEFAULT_REG_MODEL_PATH,
) -> None:
    model_state["path"] = str(cls_path)
    if not cls_path.exists():
        model_state["loaded"] = False
        model_state["artifact"] = None
        model_state["cls_metrics"] = {}
        model_state["error"] = f"Файл модели классификации не найден: {cls_path}"
    else:
        try:
            model_state["artifact"] = joblib.load(cls_path)
            model_state["loaded"] = True
            model_state["error"] = None
            model_state["cls_metrics"] = _extract_cls_metrics(cls_path)
        except Exception as exc:  # noqa: BLE001
            model_state["loaded"] = False
            model_state["artifact"] = None
            model_state["error"] = f"Ошибка загрузки классификатора: {exc}"

    model_state["reg_path"] = str(reg_path)
    if not REGRESSION_AVAILABLE:
        model_state["reg_loaded"] = False
        model_state["reg_artifact"] = None
        model_state["reg_error"] = "Модуль src/regression не найден в репозитории"
    elif not reg_path.exists():
        model_state["reg_loaded"] = False
        model_state["reg_artifact"] = None
        model_state["reg_metrics"] = {}
        model_state["reg_error"] = f"Файл модели регрессии не найден: {reg_path}"
    else:
        try:
            model_state["reg_artifact"] = joblib.load(reg_path)
            model_state["reg_loaded"] = True
            model_state["reg_error"] = None
            model_state["reg_metrics"] = _extract_reg_metrics(reg_path)
        except Exception as exc:  # noqa: BLE001
            model_state["reg_loaded"] = False
            model_state["reg_artifact"] = None
            model_state["reg_error"] = f"Ошибка загрузки регрессора: {exc}"

    # Warm up similar-well reference database
    try:
        similar_well_index.load()
    except Exception:  # noqa: BLE001
        pass


def get_health_info() -> dict[str, Any]:
    artifact = model_state["artifact"]
    thr = float(artifact["threshold"]) if artifact else None
    red_thr = (
        float(artifact["red_threshold"])
        if artifact and artifact.get("red_threshold") is not None
        else thr
    )
    crit_thr = _get_critical_threshold(artifact, red_thr) if red_thr is not None else None
    return {
        "status": "ok",
        "model_loaded": model_state["loaded"],
        "model_path": model_state["path"],
        "error": model_state["error"],
        "reg_model_loaded": model_state["reg_loaded"],
        "reg_model_path": model_state["reg_path"],
        "reg_error": model_state["reg_error"],
        "physics_available": PHYSICS_AVAILABLE,
        "similarity_loaded": similar_well_index.loaded,
        "similarity_reference_count": int(len(similar_well_index.Z_ref_)) if similar_well_index.loaded else 0,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "threshold": thr,
        "red_threshold": red_thr,
        "critical_threshold": crit_thr,
        "model_metrics": {
            "classification": model_state.get("cls_metrics") or {},
            "regression": model_state.get("reg_metrics") or {},
        },
    }


def _format_feature_value(feature_name: str, val: Any) -> str | None:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in EMPTY_TOKENS:
            return None
        return s

    num = _safe_float(val)
    if num is None:
        return str(val).strip() or None

    fl = feature_name.lower()
    if "%" in fl or "обводн" in fl:
        return f"{num:.1f}%"
    if "температур" in fl or "ос" in fl or "°c" in fl or "°с" in fl:
        return f"{num:.1f} °C"
    if any(k in fl for k in ("so4", "cl-", "cl ", "hco3", "ca2", "mg2", "na+", "fe", "h2s", "co2", "минерал", "мг/л")):
        return f"{num:.1f} мг/л" if abs(num) < 10 else f"{num:.0f} мг/л"
    if "м3/сут" in fl or "м³/сут" in fl or "дебит" in fl:
        return f"{num:.1f} м³/сут"
    if "кг/м3" in fl or "плотност" in fl:
        return f"{num:.0f} кг/м³"
    if "мм" in fl or "диаметр" in fl or "толщин" in fl:
        return f"{num:.1f} мм"
    if fl.endswith(", м") or "глубин" in fl:
        return f"{num:.0f} м"
    if "атм" in fl or "давлен" in fl:
        return f"{num:.1f} атм"
    if abs(num) >= 100:
        return f"{num:.0f}"
    return f"{num:.2f}".rstrip("0").rstrip(".")


def parse_top_factors(
    explanation: str,
    row_values: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not explanation:
        return []
    norm_lookup: dict[str, Any] = {}
    if row_values:
        for k, v in row_values.items():
            norm_lookup[str(k).strip().lower()] = v

    factors: list[dict[str, Any]] = []
    for part in str(explanation).split(";"):
        chunk = part.strip()
        if not chunk:
            continue
        match = FACTOR_RE.match(chunk)
        if match:
            feat = match.group(1).strip()
            shap_val: float | None = float(match.group(2))
        else:
            feat = chunk
            shap_val = None

        raw_val = None
        if row_values is not None:
            if feat in row_values:
                raw_val = row_values[feat]
            else:
                raw_val = norm_lookup.get(feat.lower())

        disp_val = _format_feature_value(feat, raw_val)
        factors.append(
            {
                "feature": feat,
                "shap_value": shap_val,
                "display_value": disp_val,
            }
        )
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
    errors: list[str] = []
    warnings: list[str] = []

    if df_raw is None or df_raw.empty:
        raise ValueError("Таблица не содержит строк с данными.")

    df = df_raw.copy().reset_index(drop=True)
    df.columns = [str(c).strip() for c in df.columns]

    dup_cols = df.columns[df.columns.duplicated()].unique().tolist()
    if dup_cols:
        warnings.append(f"Обнаружены дублирующиеся столбцы (взяты первые): {dup_cols}")
        df = df.loc[:, ~df.columns.duplicated()]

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

    if WATER_FLOW not in df.columns:
        if FLOW in df.columns and WATER_CUT in df.columns:
            flow_s = validate_and_parse_numeric(df[FLOW], FLOW, errors)
            wc_s = validate_and_parse_numeric(df[WATER_CUT], WATER_CUT, errors)
            df[WATER_FLOW] = flow_s * wc_s / 100.0
        else:
            errors.append(
                f"Отсутствует столбец «{WATER_FLOW}» (и нет «{FLOW}» / «{WATER_CUT}» для его расчёта)."
            )

    missing_cls = [c for c in FEATURES if c not in df.columns]
    if missing_cls:
        errors.append(
            f"Отсутствуют обязательные столбцы для модели классификации ({len(missing_cls)} шт.): "
            + ", ".join(missing_cls)
        )

    if errors:
        raise ValueError("Ошибки валидации таблицы:\n• " + "\n• ".join(errors))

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
    meta["wall_mm"] = (
        to_float_series(df["Толщина стенки НКТ, мм"])
        if "Толщина стенки НКТ, мм" in df.columns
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
    meta["data_completeness"] = (cls_df.notna().mean(axis=1) * 100.0).round(1)
    return X_cls, wells, meta, X_reg, warnings, df


def _combine_priority_level(prob: float, rbi_zone: str | None, t_med: float, t_hi: float, t_crit: float) -> tuple[str, bool]:
    """Combine ML calibrated probability thresholds (top_15 / top_25 / oof_f1) with RBI fail-safe zone."""
    ml_lvl = (
        "critical" if prob >= t_crit
        else "high" if prob >= t_hi
        else "medium" if prob >= t_med
        else "low"
    )
    rbi_lvl = _RBI_TO_LEVEL.get(str(rbi_zone or "").lower(), "low")
    if PRIORITY_LEVELS[rbi_lvl]["order"] > PRIORITY_LEVELS[ml_lvl]["order"]:
        return rbi_lvl, True
    return ml_lvl, False


def run_inference(
    X_cls: pd.DataFrame,
    wells: pd.Series,
    meta: pd.DataFrame,
    X_reg: pd.DataFrame | None = None,
    warnings: list[str] | None = None,
    df_raw: pd.DataFrame | None = None,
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
    critical_threshold = _get_critical_threshold(artifact, red_threshold)

    pred_df = build_prediction_frame(
        X=X_cls,
        wells=wells,
        estimator=artifact["estimator"],
        threshold=threshold,
        red_threshold=red_threshold,
    )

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

    # Deterministic physical RBI layer (src/physics.py)
    raw_source = df_raw if df_raw is not None else df_physics
    phys_list = None
    if PHYSICS_AVAILABLE:
        try:
            raw_for_phys = raw_source if raw_source is not None else X_cls
            pred_rates = reg_df["pred_rate_mm_yr"] if (reg_df is not None and "pred_rate_mm_yr" in reg_df.columns) else None
            pred_p90s = reg_df["pred_p90_mm_yr"] if (reg_df is not None and "pred_p90_mm_yr" in reg_df.columns) else None
            phys_list = evaluate_physics_batch(
                df_raw=raw_for_phys,
                probs=pred_df["prob_corrosion"],
                yellow_threshold=threshold,
                red_threshold=red_threshold,
                pred_rates=pred_rates,
                pred_p90s=pred_p90s,
            )
        except Exception as exc:  # noqa: BLE001
            phys_list = None
            warn_list.append(f"Физический RBI-слой пропущен: {exc}")

    # Vectorized similar-wells lookup against reference DB (N=1059)
    sim_list = similar_well_index.query_batch(X_cls, wells, top_k=5, threshold=SIMILARITY_THRESHOLD)

    records: list[dict[str, Any]] = []
    for pos, (idx, row) in enumerate(pred_df.iterrows()):
        prob_ml = float(row["prob_corrosion"])
        explanation = str(row["top_features_explanation"])
        m_depth = meta.at[idx, "depth"]
        m_wall = meta.at[idx, "wall_mm"]
        m_rate = meta.at[idx, "rate"]
        m_fact = meta.at[idx, "fact_corrosion"]
        m_comp = meta.at[idx, "data_completeness"] if "data_completeness" in meta.columns else np.nan
        phys = phys_list[pos].to_dict() if phys_list is not None else {}
        row_vals = X_cls.loc[idx].to_dict()
        if raw_source is not None and pos < len(raw_source):
            for k, v in raw_source.iloc[pos].to_dict().items():
                if k not in row_vals or pd.isna(row_vals[k]):
                    row_vals[k] = v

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

        rbi_zone = None
        rbi_adjusted_pof = prob_ml
        rbi_cof_level = None
        rbi_status = "minimal_cls_only"
        rbi_override = False
        rbi_override_reason = None
        rbi_mechanisms: list[dict[str, Any]] = []
        rbi_warnings: list[str] = []
        rbi_rec = ""
        t_wh_ramey = None

        if phys_list is not None:
            pa = phys_list[pos]
            rbi_zone = str(pa.failure_risk_zone)
            rbi_adjusted_pof = float(pa.adjusted_pof_score)
            rbi_cof_level = str(pa.cof_level)
            rbi_status = str(pa.physics_status)
            rbi_override = bool(pa.risk_override_applied)
            rbi_override_reason = pa.override_reason or None
            rbi_rec = str(pa.engineering_recommendation or "")
            t_wh_ramey = _safe_float(pa.metrics.get("t_wh_ramey_c"))
            rbi_mechanisms = [m.to_dict() for m in pa.triggered_mechanisms]
            rbi_warnings = list(pa.data_quality_warnings)

        priority_level, elevated_by_rbi = _combine_priority_level(
            prob_ml, rbi_zone, threshold, red_threshold, critical_threshold
        )
        lvl_meta = PRIORITY_LEVELS[priority_level]
        final_rec = rbi_rec if rbi_rec else lvl_meta["recommendation"]

        # GOST 633-80 / 31446-2017 (12.5% wall thickness tolerance / early-inspection indicator)
        wall_val = None if pd.isna(m_wall) else float(m_wall)
        gost_125_loss_mm = round(0.125 * wall_val, 3) if wall_val and wall_val > 0 else None
        gost_125_days = (
            int(round(0.125 * wall_val / pred_rate * 365.0))
            if (wall_val and wall_val > 0 and pred_rate and pred_rate > 0)
            else None
        )

        # Per-well data completeness (% non-empty across pre-diagnostic input columns)
        row_raw = raw_source.iloc[pos] if raw_source is not None else X_cls.iloc[pos]
        non_diag_cols = [
            c for c in row_raw.index
            if c not in (
                "№",
                "Факты выявления коррозии НКТ на скважине",
                "Зафиксированная скорость коррозии, мм/год",
                "Группа прочности поврежденной НКТ",
                "Тип повреждения",
                "Степень достоверности данных по повреждениям",
                "Отказы за весь период, кол-во",
            )
        ]
        if non_diag_cols:
            filled = sum(
                1 for c in non_diag_cols
                if pd.notna(row_raw[c]) and str(row_raw[c]).strip().lower() not in EMPTY_TOKENS
            )
            data_completeness_pct = round(100.0 * filled / len(non_diag_cols), 1)
        else:
            data_completeness_pct = 100.0

        # Physical telemetry for charts & well card
        temp_res = _safe_float(X_cls.at[idx, TEMP])
        water_cut = _safe_float(X_cls.at[idx, WATER_CUT])
        cl_val = _safe_float(X_cls.at[idx, CL])
        ph_val = _safe_float(X_cls.at[idx, PH])

        # Composite continuous priority index in [0, 100] (monotonic with level + RBI-adjusted score)
        base_score = 0.7 * prob_ml + 0.3 * rbi_adjusted_pof
        risk_index_score = round(min(100.0, max(0.0, base_score * 100.0)), 1)

        records.append(
            {
                **phys,
                "row_index": int(row["row_index"]),
                WELL: str(row[WELL]),
                "prob_corrosion": prob_ml,
                "prob_corrosion_ml": prob_ml,
                "adjusted_pof_score": round(rbi_adjusted_pof, 4),
                "risk_index_score": risk_index_score,
                "pred_label": int(row["pred_label"]),
                "threshold": threshold,
                "red_threshold": red_threshold,
                "critical_threshold": critical_threshold,
                "risk_rank": int(row["risk_rank"]),  # recomputed below by 4-level composite priority
                "risk_zone": priority_level,
                "risk_level_ru": lvl_meta["label_ru"],
                "priority_label_ru": lvl_meta["priority_ru"],
                "risk_interpretation": lvl_meta["interpretation"],
                "elevated_by_rbi": elevated_by_rbi,
                "rbi_zone": rbi_zone,
                "cof_level": rbi_cof_level,
                "physics_status": rbi_status,
                "risk_override_applied": rbi_override,
                "override_reason": rbi_override_reason,
                "triggered_mechanisms": rbi_mechanisms,
                "data_quality_warnings": rbi_warnings,
                "recommendation": final_rec,
                "top_features_explanation": explanation,
                "top_factors": parse_top_factors(explanation, row_vals),
                "pred_rate_mm_yr": pred_rate,
                "pred_p10_mm_yr": pred_p10,
                "pred_p90_mm_yr": pred_p90,
                "prediction_regime": pred_regime,
                "rate_explanation": rate_expl,
                "wall_thickness_mm": wall_val,
                "gost_125_loss_mm": gost_125_loss_mm,
                "gost_125_days": gost_125_days,
                "est_inspection_interval_days": (
                    int(round(0.5 * 0.12 * wall_val / pred_rate * 365.0))
                    if (wall_val and wall_val > 0 and pred_rate and pred_rate > 0)
                    else None
                ),
                "data_completeness_pct": data_completeness_pct,
                "data_completeness": data_completeness_pct if pd.isna(m_comp) else float(m_comp),
                "temp_res_c": temp_res,
                "temp_wh_ramey_c": t_wh_ramey,
                "water_cut": water_cut,
                "cl_mg_l": cl_val,
                "ph": ph_val,
                "field": str(meta.at[idx, "field"]) or "—",
                "depth": None if pd.isna(m_depth) else float(m_depth),
                "rate": None if pd.isna(m_rate) else float(m_rate),
                "fact_corrosion": None if pd.isna(m_fact) else int(m_fact),
                "similar_wells": sim_list[pos],
            }
        )

    # Deterministic 1-based priority ranking by (4-level order desc, adjusted_pof desc, prob_corrosion desc)
    ranked_indices = sorted(
        range(len(records)),
        key=lambda i: (
            -PRIORITY_LEVELS[records[i]["risk_zone"]]["order"],
            -records[i]["adjusted_pof_score"],
            -records[i]["prob_corrosion"],
            records[i]["row_index"],
        ),
    )
    for rank_pos, rec_idx in enumerate(ranked_indices, start=1):
        records[rec_idx]["risk_rank"] = rank_pos

    # Compute live classification & regression metrics if ground-truth columns are present
    live_cls: dict[str, Any] = {"n_cls": 0}
    y_fact = meta["fact_corrosion"]
    cls_mask = y_fact.notna() & y_fact.isin([0, 1])
    if int(cls_mask.sum()) >= 2:
        y_true_cls = y_fact[cls_mask].astype(int).to_numpy()
        y_prob_cls = pred_df.loc[cls_mask, "prob_corrosion"].astype(float).to_numpy()
        y_pred_cls = (y_prob_cls >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_cls, y_pred_cls, labels=[0, 1]).ravel()
        prec = float(precision_score(y_true_cls, y_pred_cls, zero_division=0))
        rec = float(recall_score(y_true_cls, y_pred_cls, zero_division=0))
        f1 = float(f1_score(y_true_cls, y_pred_cls, zero_division=0))
        f2 = float((5.0 * prec * rec) / (4.0 * prec + rec)) if (prec + rec) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else None
        npv = float(tn / (tn + fn)) if (tn + fn) > 0 else None
        has_two = len(np.unique(y_true_cls)) == 2
        live_cls = {
            "n_cls": int(cls_mask.sum()),
            "n_pos": int(y_true_cls.sum()),
            "pr_auc": _safe_float(average_precision_score(y_true_cls, y_prob_cls)) if has_two else None,
            "roc_auc": _safe_float(roc_auc_score(y_true_cls, y_prob_cls)) if has_two else None,
            "f1": _safe_float(f1),
            "recall": _safe_float(rec),
            "precision": _safe_float(prec),
            "specificity": _safe_float(spec) if spec is not None else None,
            "npv": _safe_float(npv) if npv is not None else None,
            "f2": _safe_float(f2),
            "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        }

    live_r2: float | None = None
    live_mae: float | None = None
    live_reg_n = 0
    if reg_df is not None:
        y_rate = meta["rate"]
        reg_mask = y_rate.notna() & (y_rate > 0)
        if int(reg_mask.sum()) >= 2:
            y_true_reg = y_rate[reg_mask].astype(float).to_numpy()
            y_pred_reg = reg_df.loc[reg_mask, "pred_rate_mm_yr"].astype(float).to_numpy()
            live_r2 = _safe_float(r2_score(y_true_reg, y_pred_reg))
            live_mae = _safe_float(mean_absolute_error(y_true_reg, y_pred_reg))
            live_reg_n = int(reg_mask.sum())

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "model_loaded": True,
        "reg_model_loaded": reg_df is not None,
        "physics_loaded": phys_list is not None,
        "physics_enabled": phys_list is not None,
        "similarity_loaded": similar_well_index.loaded,
        "count": len(records),
        "threshold": threshold,
        "red_threshold": red_threshold,
        "critical_threshold": critical_threshold,
        "elapsed_ms": elapsed_ms,
        "warnings": warn_list,
        "model_metrics": {
            "classification": model_state.get("cls_metrics") or {},
            "regression": model_state.get("reg_metrics") or {},
        },
        "live_metrics": {
            **live_cls,
            "r2": live_r2,
            "mae": live_mae,
            "n_reg": live_reg_n,
        },
        "predictions": records,
    }
