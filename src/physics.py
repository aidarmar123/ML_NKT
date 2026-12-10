"""Deterministic physical RBI risk layer (PoF modifiers, CoF, P0 safety overrides) for ML_NKT.

Strictly separated from ML feature matrices (X_cls / X_reg): never reads post-diagnostic
leakage columns or current run-time (ННО), degrades gracefully on partial inputs, and
enforces fail-safe engineering rules (ISO 15156-2 H2S/SSC, FeCO3 film guardrails,
coarse-quantized abrasion, wall allowance, and CoF risk matrix).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd

from src.data import (
    CA,
    CL,
    CO2,
    CO2_MOL,
    CO3,
    FLOW,
    FORBIDDEN_COLUMNS,
    HCO3,
    IONS,
    P_RES,
    P_WH,
    PH,
    SO4,
    TEMP,
    TUBING_DIAM,
    WATER_CUT,
)
from src.features import TUBING_INNER_DIAM_M

# 1 atm = 1.01325 bar (consistent with src/regression/features.py).
ATM_TO_BAR = 1.01325

# Exact optional physical / passport columns from data/splits & Данные.xlsx.
H2S_MG = "H2S, мг/л"
H2S_MOL = "H2S, % мол."
KVCH = "Cреднее значение КВЧ, мг/л"
WATER_DENSITY = "Плотность воды, кг/м3"
GOR = "Газовый фактор м3/т"
WELL_DEPTH = "Глубина скважины, м"
PUMP_DEPTH = "Глубина спуска насоса, м"
WALL_THICKNESS = "Толщина стенки НКТ, мм"
STEEL_TOP = "Материал НКТ группа прочности (вверх подвески НКТ)"
STEEL_MID = "Материал НКТ группа прочности(середина подвески НКТ)"
STEEL_BOT = "Материал НКТ группа прочности (низ подвески НКТ)"

# Post-diagnostic / leakage / non-physical columns strictly ignored by the physical layer.
PHYSICS_FORBIDDEN_COLUMNS: frozenset[str] = (FORBIDDEN_COLUMNS - {KVCH}) | frozenset(
    {
        "ННО текущ., сут",
        "марка стали",
        "Тип насоса",
    }
)

# Column aliases to handle Cyrillic/Latin homoglyphs and minor punctuation variations in uploads.
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    KVCH: (KVCH, "Среднее значение КВЧ, мг/л"),
    STEEL_MID: (STEEL_MID, "Материал НКТ группа прочности (середина подвески НКТ)"),
    CO2_MOL: (CO2_MOL, "CO2, % мол."),
    CO2: (CO2, "CO2, мг/л", "СО2, мг/л"),
    FLOW: (FLOW, "Средний дебит по жидкости, м3"),
    WATER_CUT: (WATER_CUT, "Средняя обводненность, %"),
    TEMP: (TEMP, "Температура пластовая, °C", "Температура пластовая, C"),
}

# Steel strength grade classification for H2S SSC (GOST 633-80 / 31446 / API 5CT / ISO 15156-2).
_SSC_HIGH_RISK_GRADES: frozenset[str] = frozenset({"Р-110", "P-110", "P110", "Р110", "М", "M", "Л"})
_SSC_MODERATE_RISK_GRADES: frozenset[str] = frozenset({"Е", "E", "К", "K", "Д", "D", "N-80", "N80", "J-55", "J55"})
_SOUR_RESISTANT_GRADES: frozenset[str] = frozenset({"L-80", "L80", "Кс", "Ес", "Лс", "Дс", "C-90", "C90", "T-95", "T95"})
_SSC_CLASS_RANK: dict[str, int] = {
    "sour_resistant": 0,
    "unknown": 1,
    "ssc_moderate_risk": 2,
    "ssc_high_risk": 3,
}

RiskZone = Literal["critical", "red", "yellow", "green"]
MlRiskZone = Literal["red", "yellow", "green"]
CofLevel = Literal["low", "medium", "high", "catastrophic"]
PhysicsStatus = Literal["full", "partial", "minimal_cls_only"]

_ZONE_ORDER: dict[str, int] = {"green": 0, "yellow": 1, "red": 2, "critical": 3}
_COF_RANK: dict[CofLevel, int] = {"low": 1, "medium": 2, "high": 3, "catastrophic": 4}

# Log-odds guardrail limits (prevents double-counting with ML while allowing meaningful corrections).
MIN_DELTA_LOGIT = -0.55
MAX_DELTA_LOGIT = 1.00

# RBI risk matrix: (pof_zone, cof_level) -> failure_risk_zone.
_RBI_MATRIX: dict[tuple[MlRiskZone, CofLevel], RiskZone] = {
    ("green", "low"): "green",
    ("green", "medium"): "green",
    ("green", "high"): "green",
    ("green", "catastrophic"): "yellow",
    ("yellow", "low"): "yellow",
    ("yellow", "medium"): "yellow",
    ("yellow", "high"): "red",
    ("yellow", "catastrophic"): "red",
    ("red", "low"): "red",
    ("red", "medium"): "red",
    ("red", "high"): "red",
    ("red", "catastrophic"): "critical",
}


@dataclass(frozen=True)
class TriggeredMechanism:
    code: str
    priority: Literal["P0", "P1", "P2", "P3"]
    effect: Literal["override_critical", "override_red", "increase_pof", "dampen_pof", "cof", "warning"]
    delta_logit: float
    summary_ru: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "priority": self.priority,
            "effect": self.effect,
            "delta_logit": round(float(self.delta_logit), 4),
            "summary_ru": self.summary_ru,
        }


@dataclass(frozen=True)
class PhysicsAssessment:
    failure_risk_zone: RiskZone
    ml_risk_zone: MlRiskZone
    risk_override_applied: bool
    override_reason: str | None
    prob_corrosion_ml: float
    physics_delta_logit: float
    adjusted_pof_score: float
    feco3_protection_applied: bool
    cof_level: CofLevel
    cof_score: int
    cof_drivers: tuple[str, ...]
    physics_status: PhysicsStatus
    missing_optional_inputs: tuple[str, ...]
    data_quality_warnings: tuple[str, ...]
    metrics: dict[str, float | str | None]
    triggered_mechanisms: tuple[TriggeredMechanism, ...]
    engineering_recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_risk_zone": self.failure_risk_zone,
            "ml_risk_zone": self.ml_risk_zone,
            "risk_override_applied": self.risk_override_applied,
            "override_reason": self.override_reason,
            "prob_corrosion_ml": round(float(self.prob_corrosion_ml), 6),
            "physics_delta_logit": round(float(self.physics_delta_logit), 4),
            "adjusted_pof_score": round(float(self.adjusted_pof_score), 6),
            "feco3_protection_applied": self.feco3_protection_applied,
            "cof_level": self.cof_level,
            "cof_score": int(self.cof_score),
            "cof_drivers": list(self.cof_drivers),
            "physics_status": self.physics_status,
            "missing_optional_inputs": list(self.missing_optional_inputs),
            "data_quality_warnings": list(self.data_quality_warnings),
            "physics_metrics": self.metrics,
            "triggered_mechanisms": [m.to_dict() for m in self.triggered_mechanisms],
            "engineering_recommendation": self.engineering_recommendation,
        }


def _lookup_raw(row: Mapping[str, Any], canonical: str) -> tuple[bool, Any]:
    """Return (column_present, value) checking canonical name and known homoglyph aliases."""
    for name in _COLUMN_ALIASES.get(canonical, (canonical,)):
        if name in row:
            return True, row[name]
    return False, None


def _to_float(val: Any) -> float | None:
    """Safely parse numeric value (handles Russian commas, spaces, 'комб.', NaN, None)."""
    if val is None:
        return None
    if isinstance(val, (int, float, np.number)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip().replace("\u00a0", "").replace(" ", "").replace(",", ".")
    if not s or s.lower() in {"nan", "none", "null", "—", "-"}:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _to_clean_str(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null", "—", "-"}:
        return None
    return s


def _logit(p: float) -> float:
    pc = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _ml_zone(p: float, yellow_thr: float, red_thr: float) -> MlRiskZone:
    hi = max(float(yellow_thr), float(red_thr))
    lo = min(float(yellow_thr), float(red_thr))
    if p >= hi:
        return "red"
    if p >= lo:
        return "yellow"
    return "green"


def _max_zone(a: RiskZone, b: RiskZone) -> RiskZone:
    return a if _ZONE_ORDER[a] >= _ZONE_ORDER[b] else b


def _quantize_kvch(val: float | None) -> str | None:
    """Coarse 4-bin quantization of rounded КВЧ to destroy decimal-precision leakage artifact."""
    if val is None or val < 0.0:
        return None
    rounded = int(round(val))
    if rounded < 100:
        return "low"
    if rounded < 300:
        return "moderate"
    if rounded < 500:
        return "high"
    return "extreme"


def _classify_steel_grade(grade: str | None) -> str:
    if not grade:
        return "unknown"
    g = grade.strip()
    if g in _SOUR_RESISTANT_GRADES or g.upper() in {"L-80", "L80", "C-90", "C90", "T-95", "T95"}:
        return "sour_resistant"
    if g in _SSC_HIGH_RISK_GRADES or g.upper() in {"P-110", "P110", "Р-110", "Р110"}:
        return "ssc_high_risk"
    if g in _SSC_MODERATE_RISK_GRADES:
        return "ssc_moderate_risk"
    return "unknown"


def _evaluate_steel_sections(
    top: str | None, mid: str | None, bot: str | None
) -> tuple[str | None, str | None, str, bool]:
    """Return (worst_grade, top_grade, aggregate_ssc_class, top_section_susceptible)."""
    sections = [top, mid, bot]
    present = [(g, _classify_steel_grade(g)) for g in sections if g is not None]
    top_cls = _classify_steel_grade(top)
    top_susceptible = top_cls in {"ssc_high_risk", "ssc_moderate_risk", "unknown"}

    if not present:
        return None, None, "unknown", True

    # Worst-case class across populated sections; require non-missing top for sour_resistant.
    worst_grade, worst_cls = max(present, key=lambda item: _SSC_CLASS_RANK[item[1]])
    if worst_cls == "sour_resistant" and top is None:
        worst_cls = "unknown"
    return worst_grade, top, worst_cls, top_susceptible


def _round_opt(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _build_recommendation(
    zone: RiskZone,
    override_reason: str | None,
    cof_level: CofLevel,
    feco3_applied: bool,
    mechanisms: list[TriggeredMechanism],
    warnings: list[str],
) -> str:
    parts: list[str] = []
    if zone == "critical":
        if override_reason:
            parts.append(f"КРИТИЧЕСКИЙ ПРИОРИТЕТ (HSE/аварийный барьер): {override_reason}.")
        else:
            parts.append("КРИТИЧЕСКИЙ ПРИОРИТЕТ: высокая вероятность отказа при катастрофических последствиях.")
        parts.append("Немедленная проверка программы ингибирования, герметичности и соответствия стали (ISO 15156-2 / КРС).")
    elif zone == "red":
        if override_reason:
            parts.append(f"ВЫСОКИЙ РИСК ОТКАЗА (физический барьер): {override_reason}.")
        else:
            parts.append("Высокий риск отказа НКТ — срочный осмотр / усиленное ингибирование.")
        if cof_level in {"high", "catastrophic"}:
            parts.append(f"Повышенная тяжесть последствий (CoF={cof_level}): приоритезировать в плане КРС/диагностики.")
    elif zone == "yellow":
        parts.append("Повышенный риск — дополнительная диагностика и контроль параметров среды.")
    else:
        parts.append("Штатный режим эксплуатации и плановый контроль.")

    if feco3_applied:
        parts.append(
            "Условия для защитной плёнки FeCO₃ оценены по T_пласт; в охлаждённой верхней части колонны НКТ защита может отсутствовать."
        )
    elif any(m.code == "P1_CACO3_UNDERDEPOSIT" for m in mechanisms):
        parts.append("Риск солеотложения CaCO₃ и подплёночной коррозии — оценить потребность в ингибиторе солеотложения.")

    if "h2s_low_wc_condensation_ssc_risk" in warnings:
        parts.append(
            "Низкая обводнённость (<5%) снижает риск равномерной коррозии, но НЕ снимает риск SSC, конденсации влаги вверху НКТ и токсичности H₂S."
        )

    if zone in {"red", "critical"}:
        parts.append("Убедиться в фактической подаче ингибитора коррозии (данные об ингибировании отсутствуют в таблице).")

    return " ".join(parts)


def evaluate_well_physics(
    row: Mapping[str, Any],
    prob_corrosion: float,
    yellow_threshold: float,
    red_threshold: float,
    pred_rate_mm_yr: float | None = None,
    pred_p90_mm_yr: float | None = None,
) -> PhysicsAssessment:
    """Evaluate deterministic physical failure risk (RBI) for a single well record.

    Parameters
    ----------
    row : Mapping[str, Any]
        Well parameters (from 18-column classification input up to full raw table).
        Columns in PHYSICS_FORBIDDEN_COLUMNS are never accessed.
    prob_corrosion : float
        Calibrated ML probability of corrosion detection in [0, 1].
    yellow_threshold, red_threshold : float
        Operating thresholds of the ML classifier.
    pred_rate_mm_yr, pred_p90_mm_yr : float | None
        Optional predicted corrosion rate (mm/yr) from src/regression.
    """
    p_ml = float(prob_corrosion)
    if not math.isfinite(p_ml) or p_ml < 0.0 or p_ml > 1.0:
        raise ValueError(f"prob_corrosion must be finite in [0, 1], got {prob_corrosion!r}")

    ml_zone = _ml_zone(p_ml, yellow_threshold, red_threshold)
    mechanisms: list[TriggeredMechanism] = []
    warnings: list[str] = []
    missing_opt: list[str] = []

    # --- 1. Parse core inputs (strictly avoiding PHYSICS_FORBIDDEN_COLUMNS) ---
    temp_c = _to_float(_lookup_raw(row, TEMP)[1])
    p_wh_raw = _to_float(_lookup_raw(row, P_WH)[1])
    p_res = _to_float(_lookup_raw(row, P_RES)[1])
    ph = _to_float(_lookup_raw(row, PH)[1])
    wc = _to_float(_lookup_raw(row, WATER_CUT)[1])
    q_liq = _to_float(_lookup_raw(row, FLOW)[1])
    co2_mol = _to_float(_lookup_raw(row, CO2_MOL)[1])
    co2_mg = _to_float(_lookup_raw(row, CO2)[1])
    tubing_diam_str = _to_clean_str(_lookup_raw(row, TUBING_DIAM)[1])

    ca = _to_float(_lookup_raw(row, CA)[1])
    cl = _to_float(_lookup_raw(row, CL)[1])
    so4 = _to_float(_lookup_raw(row, SO4)[1])
    hco3 = _to_float(_lookup_raw(row, HCO3)[1])
    co3 = _to_float(_lookup_raw(row, CO3)[1])
    ion_vals = [_to_float(_lookup_raw(row, ion)[1]) for ion in IONS]
    ion_sum_7 = sum(ion_vals) if all(v is not None for v in ion_vals) else None  # type: ignore[arg-type]

    # --- 2. Parse optional physical / passport columns with presence tracking ---
    has_h2s_mol, h2s_mol_raw = _lookup_raw(row, H2S_MOL)
    has_h2s_mg, h2s_mg_raw = _lookup_raw(row, H2S_MG)
    h2s_mol = _to_float(h2s_mol_raw) if has_h2s_mol else None
    h2s_mg = _to_float(h2s_mg_raw) if has_h2s_mg else None

    has_kvch, kvch_raw = _lookup_raw(row, KVCH)
    kvch_val = _to_float(kvch_raw) if has_kvch else None
    kvch_bin = _quantize_kvch(kvch_val)

    has_gor, gor_raw = _lookup_raw(row, GOR)
    gor = _to_float(gor_raw) if has_gor else None

    has_rho, rho_raw = _lookup_raw(row, WATER_DENSITY)
    water_density = _to_float(rho_raw) if has_rho else None

    has_well_d, well_d_raw = _lookup_raw(row, WELL_DEPTH)
    has_pump_d, pump_d_raw = _lookup_raw(row, PUMP_DEPTH)
    well_depth = _to_float(well_d_raw) if has_well_d else None
    pump_depth = _to_float(pump_d_raw) if has_pump_d else None

    has_wall, wall_raw = _lookup_raw(row, WALL_THICKNESS)
    wall_mm = _to_float(wall_raw) if has_wall else None
    if has_wall and wall_mm is None and _to_clean_str(wall_raw) is not None:
        warnings.append("wall_thickness_combined_or_invalid")

    has_st_top, st_top_raw = _lookup_raw(row, STEEL_TOP)
    has_st_mid, st_mid_raw = _lookup_raw(row, STEEL_MID)
    has_st_bot, st_bot_raw = _lookup_raw(row, STEEL_BOT)
    has_steel_cols = has_st_top or has_st_mid or has_st_bot
    worst_steel, top_steel, steel_ssc_class, top_susceptible = _evaluate_steel_sections(
        _to_clean_str(st_top_raw) if has_st_top else None,
        _to_clean_str(st_mid_raw) if has_st_mid else None,
        _to_clean_str(st_bot_raw) if has_st_bot else None,
    )

    # Track completeness of the 5 optional physics groups.
    optional_groups = {
        "H2S": (has_h2s_mol or has_h2s_mg) and (h2s_mol is not None or h2s_mg is not None),
        "КВЧ": has_kvch and kvch_bin is not None,
        "группа_прочности_НКТ": has_steel_cols and worst_steel is not None,
        "глубины_скважины_и_ЭЦН": (well_depth is not None) or (pump_depth is not None),
        "толщина_стенки_НКТ": has_wall and wall_mm is not None,
    }
    for gname, ok in optional_groups.items():
        if not ok:
            missing_opt.append(gname)

    any_opt_col_present = any((has_h2s_mol, has_h2s_mg, has_kvch, has_steel_cols, has_well_d, has_pump_d, has_wall))
    if not missing_opt:
        physics_status: PhysicsStatus = "full"
    elif not any_opt_col_present:
        physics_status = "minimal_cls_only"
    else:
        physics_status = "partial"

    if not optional_groups["H2S"]:
        warnings.append("h2s_ssc_unchecked")
    if not optional_groups["КВЧ"]:
        warnings.append("abrasion_unchecked")

    # --- 3. Derived physical quantities & P3 data-quality diagnostics ---
    p_wh_valid: float | None = None
    if p_wh_raw is not None:
        if p_wh_raw <= 0.1:
            warnings.append("p_wh_placeholder_le_0.1")
        else:
            p_wh_valid = p_wh_raw

    if p_res is None or p_res <= 0.0:
        warnings.append("p_res_missing")
        p_res_valid: float | None = None
    else:
        p_res_valid = p_res

    d_in = TUBING_INNER_DIAM_M.get(tubing_diam_str) if tubing_diam_str else None
    if tubing_diam_str and d_in is None:
        warnings.append("tubing_diam_combined_or_unknown")

    area_m2 = (math.pi * (d_in ** 2) / 4.0) if d_in is not None else None
    v_sl_proxy = (
        (q_liq / 86400.0) / area_m2
        if (q_liq is not None and q_liq >= 0.0 and area_m2 is not None)
        else None
    )

    # Partial pressures in bar (1 atm = 1.01325 bar).
    pco2_res_bar = (
        p_res_valid * ATM_TO_BAR * co2_mol / 100.0
        if (p_res_valid is not None and co2_mol is not None and co2_mol >= 0.0)
        else None
    )
    pco2_wh_bar = (
        p_wh_valid * ATM_TO_BAR * co2_mol / 100.0
        if (p_wh_valid is not None and co2_mol is not None and co2_mol >= 0.0)
        else None
    )
    ph2s_res_bar = (
        p_res_valid * ATM_TO_BAR * h2s_mol / 100.0
        if (p_res_valid is not None and h2s_mol is not None and h2s_mol >= 0.0)
        else None
    )
    ph2s_wh_bar = (
        p_wh_valid * ATM_TO_BAR * h2s_mol / 100.0
        if (p_wh_valid is not None and h2s_mol is not None and h2s_mol >= 0.0)
        else None
    )
    ph2s_candidates = [v for v in (ph2s_res_bar, ph2s_wh_bar) if v is not None]
    ph2s_max_bar = max(ph2s_candidates) if ph2s_candidates else None

    # P3.2 chemical consistency checks.
    if h2s_mg is not None and h2s_mol is not None:
        if (h2s_mg > 0.0 and h2s_mol == 0.0) or (h2s_mol > 0.0 and h2s_mg == 0.0):
            warnings.append("h2s_phase_mismatch")

    if water_density is not None and ion_sum_7 is not None:
        if (water_density > 1080.0 and ion_sum_7 < 40_000.0) or (
            water_density < 1005.0 and ion_sum_7 > 50_000.0
        ):
            warnings.append("water_density_salinity_mismatch")

    # Water chemistry indices (identical formulas to src/features.py, plus physics-safe partial-ion handling).
    larson_skold_idx: float | None = None
    ls_complete = False
    if cl is not None and cl >= 0.0 and hco3 is not None and hco3 >= 0.0:
        so4_complete = so4 is not None and so4 >= 0.0
        co3_complete = co3 is not None and co3 >= 0.0

        if so4_complete:
            so4_eff = float(so4)  # type: ignore[arg-type]
        else:
            so4_eff = 0.0
            warnings.append("so4_missing_ls_lower_bound")

        if co3_complete:
            co3_eff = float(co3)  # type: ignore[arg-type]
            co3_trustworthy = True
        elif ph is not None and ph < 8.3:
            # At pH < 8.3 (pK2 ≈ 10.3), CO3^2- fraction is <1% of HCO3-.
            co3_eff = 0.0
            co3_trustworthy = True
            warnings.append("co3_assumed_zero_low_ph")
        else:
            co3_eff = 0.0
            co3_trustworthy = False
            warnings.append("co3_missing_high_ph")

        ls_den = hco3 / 61.02 + 2.0 * co3_eff / 60.01
        if ls_den > 0.0:
            larson_skold_idx = (cl / 35.45 + 2.0 * so4_eff / 96.06) / ls_den
            ls_complete = so4_complete and co3_trustworthy
        else:
            warnings.append("ls_incomplete_ions")
    else:
        warnings.append("ls_incomplete_ions")

    lsi_proxy: float | None = None
    if ph is not None and ca is not None and ca >= 0.0 and hco3 is not None and hco3 >= 0.0:
        lsi_proxy = ph + math.log10(ca + 1.0) + math.log10(hco3 + 1.0)
    else:
        warnings.append("lsi_incomplete_ions")

    # Effective depth & oil rate for CoF (P2.2) + anomaly check.
    effective_depth_m: float | None = None
    if pump_depth is not None and well_depth is not None:
        if pump_depth > well_depth:
            warnings.append("pump_depth_exceeds_well_depth")
            effective_depth_m = max(pump_depth, well_depth)
        else:
            effective_depth_m = pump_depth
    elif pump_depth is not None:
        effective_depth_m = pump_depth
    elif well_depth is not None:
        effective_depth_m = well_depth

    q_oil_m3_day = (
        q_liq * (1.0 - wc / 100.0)
        if (q_liq is not None and q_liq >= 0.0 and wc is not None and 0.0 <= wc <= 100.0)
        else None
    )

    # P2.3 Wellhead gas-liquid mixture velocity proxy (guarded against WC -> 100% and sub-atmospheric gauge P_wh).
    v_mix_wh_proxy: float | None = None
    high_gas_velocity_flag = False
    if (
        gor is not None
        and gor > 0.0
        and p_wh_valid is not None
        and wc is not None
        and wc < 98.0
        and q_oil_m3_day is not None
        and q_oil_m3_day > 0.0
        and area_m2 is not None
        and v_sl_proxy is not None
        and temp_c is not None
    ):
        if p_wh_valid < 1.0:
            warnings.append("p_wh_sub_atmospheric_gauge_assumed")
        # Treat wellhead pressure as gauge (+1.0 atm -> absolute) to avoid 1/P blow-up near 0 atm.
        p_wh_abs_atm = p_wh_valid + 1.0
        t_wh_k = max(293.15, 0.5 * (temp_c + 273.15) + 0.5 * 293.15)
        q_gas_std = q_oil_m3_day * 0.85 * gor
        q_gas_wh = q_gas_std * (1.0 / p_wh_abs_atm) * (t_wh_k / 293.15) * 0.9
        v_sg_wh = (q_gas_wh / 86400.0) / area_m2
        v_mix_wh_proxy = v_sl_proxy + v_sg_wh
        high_gas_velocity_flag = v_mix_wh_proxy >= 10.0

    # --- 4. P0: Hard Safety Overrides & HSE CoF ---
    p0_override: Literal["none", "red", "critical"] = "none"
    override_reasons: list[str] = []
    cof_level: CofLevel = "low"
    cof_drivers: list[str] = []

    def _raise_cof(target: CofLevel, driver: str) -> None:
        nonlocal cof_level
        if driver not in cof_drivers:
            cof_drivers.append(driver)
        if _COF_RANK[target] > _COF_RANK[cof_level]:
            cof_level = target

    h2s_present = (ph2s_max_bar is not None and ph2s_max_bar > 0.0) or (h2s_mg is not None and h2s_mg > 0.0)
    h2s_confirmed_zero = (
        (has_h2s_mol and h2s_mol == 0.0) and (has_h2s_mg and h2s_mg == 0.0)
    )

    if h2s_present:
        if wc is not None and wc < 5.0:
            # Low WC never weakens P0.1 (condensation in upper tubing + local water segregation + gas HSE).
            warnings.append("h2s_low_wc_condensation_ssc_risk")
        ph2s_val = ph2s_max_bar or 0.0
        h2s_mg_val = h2s_mg or 0.0
        is_non_sour_steel = steel_ssc_class in {"ssc_high_risk", "ssc_moderate_risk", "unknown"}

        # P0.1 Critical SSC / ISO 15156-2 Region 3 triggers.
        crit_region3_non_sour = (ph2s_val >= 0.1 or h2s_mg_val >= 50.0) and is_non_sour_steel
        crit_high_strength = (ph2s_val >= 0.003 or h2s_mg_val >= 10.0) and steel_ssc_class == "ssc_high_risk"
        crit_extreme_sour = ph2s_val >= 1.0

        if crit_region3_non_sour or crit_high_strength or crit_extreme_sour:
            p0_override = "critical"
            reason = (
                f"Сероводородная среда (pH2S={ph2s_val:.4f} бар, H2S={h2s_mg_val:.1f} мг/л), "
                f"класс стали={steel_ssc_class}"
                + (f" (верх={top_steel})" if top_steel else "")
            )
            override_reasons.append(reason)
            _raise_cof("catastrophic", "h2s_ssc_toxic_release")
            mechanisms.append(
                TriggeredMechanism(
                    code="P0_H2S_SSC_CRITICAL",
                    priority="P0",
                    effect="override_critical",
                    delta_logit=0.0,
                    summary_ru=f"Критичный риск SSC/выброса H₂S (ISO 15156-2): {reason}.",
                )
            )
        elif ph2s_val >= 0.003 or h2s_mg_val >= 5.0:
            p0_override = "red"
            reason = (
                f"Кислая H₂S-среда (pH2S={ph2s_val:.4f} бар, H2S={h2s_mg_val:.1f} мг/л), "
                f"класс стали={steel_ssc_class}"
            )
            override_reasons.append(reason)
            if ph2s_wh_bar is not None and ph2s_wh_bar >= 0.01:
                _raise_cof("catastrophic", "h2s_wellhead_toxic_release")
            else:
                _raise_cof("high", "h2s_sour_service")
            mechanisms.append(
                TriggeredMechanism(
                    code="P0_H2S_SOUR_RED",
                    priority="P0",
                    effect="override_red",
                    delta_logit=0.0,
                    summary_ru=f"Порог сероводородной среды ISO 15156-2 превышен: {reason}.",
                )
            )
        else:
            # Trace H2S > 0 below 0.003 bar & < 5 mg/l: still raise CoF to high & block FeCO3.
            _raise_cof("high", "h2s_trace_present")
            mechanisms.append(
                TriggeredMechanism(
                    code="P0_H2S_TRACE",
                    priority="P0",
                    effect="cof",
                    delta_logit=0.0,
                    summary_ru=f"Следовые количества H₂S (pH2S={ph2s_val:.5f} бар, H2S={h2s_mg_val:.1f} мг/л): повышенный HSE-контроль, демпфирование FeCO₃ отключено.",
                )
            )

    # P0.2 High-energy wellhead depressurization (CoF escalation).
    if p_wh_valid is not None:
        if p_wh_valid >= 100.0 or (p_wh_valid >= 60.0 and gor is not None and gor >= 500.0):
            _raise_cof("catastrophic", "high_energy_wellhead_release")
            mechanisms.append(
                TriggeredMechanism(
                    code="P0_HIGH_PRESSURE_COF",
                    priority="P0",
                    effect="cof",
                    delta_logit=0.0,
                    summary_ru=(
                        f"Высокоэнергетическая устьевая среда (P_устье={p_wh_valid:.1f} атм"
                        + (f", ГФ={gor:.0f} м³/т" if gor is not None else "")
                        + "): катастрофическая тяжесть последствий при разгерметизации."
                    ),
                )
            )
        elif p_wh_valid >= 50.0:
            _raise_cof("high", "elevated_wellhead_pressure")

    # --- 5. P2.2 Remaining CoF drivers (workover depth & oil deferment) ---
    if effective_depth_m is not None:
        if effective_depth_m >= 2500.0:
            _raise_cof("high", f"deep_workover_{int(round(effective_depth_m))}m")
        elif effective_depth_m >= 1500.0:
            _raise_cof("medium", f"medium_depth_workover_{int(round(effective_depth_m))}m")

    if q_oil_m3_day is not None:
        if q_oil_m3_day >= 50.0:
            _raise_cof("high", f"high_oil_deferment_{q_oil_m3_day:.1f}m3d")
        elif q_oil_m3_day >= 15.0:
            _raise_cof("medium", f"medium_oil_deferment_{q_oil_m3_day:.1f}m3d")

    # --- 6. P1 & P2 PoF Modifiers (log-odds space) ---
    delta_raw = 0.0
    p1_local_or_erosion_flag = False
    rapid_through_wall_flag = False

    # P1.1 CO2 aggressiveness in aqueous contact.
    if wc is not None:
        severe_co2 = (
            (pco2_res_bar is not None and pco2_res_bar >= 2.0)
            or (pco2_wh_bar is not None and pco2_wh_bar >= 0.5)
        )
        moderate_co2 = (
            pco2_res_bar is not None and 0.2 <= pco2_res_bar < 2.0
        ) or (
            pco2_res_bar is None and pco2_wh_bar is None and co2_mg is not None and co2_mg >= 200.0
        )
        if severe_co2 and wc >= 30.0:
            d_co2 = 0.45 if (wc >= 70.0 and ph is not None and ph < 7.0) else 0.30
            delta_raw += d_co2
            mechanisms.append(
                TriggeredMechanism(
                    code="P1_CO2_SEVERE",
                    priority="P1",
                    effect="increase_pof",
                    delta_logit=d_co2,
                    summary_ru=(
                        f"Тяжёлый CO₂-режим в водной фазе "
                        f"(pCO₂_пл={pco2_res_bar or 0.0:.2f} бар, pCO₂_устье={pco2_wh_bar or 0.0:.2f} бар, "
                        f"WC={wc:.1f}%, pH={ph if ph is not None else float('nan'):.2f})."
                    ),
                )
            )
        elif moderate_co2 and wc >= 50.0 and ph is not None and ph < 6.5:
            delta_raw += 0.20
            mechanisms.append(
                TriggeredMechanism(
                    code="P1_CO2_ACIDIC",
                    priority="P1",
                    effect="increase_pof",
                    delta_logit=0.20,
                    summary_ru=f"Кислая CO₂-среда при высокой обводнённости (WC={wc:.1f}%, pH={ph:.2f}).",
                )
            )

    # P1.2 Chloride pitting (Larson-Skold) & CaCO3 under-deposit warning.
    chloride_pitting = (
        cl is not None
        and cl >= 15_000.0
        and larson_skold_idx is not None
        and larson_skold_idx >= 10.0
        and wc is not None
        and wc >= 30.0
    )
    if chloride_pitting:
        delta_raw += 0.25
        p1_local_or_erosion_flag = True
        mechanisms.append(
            TriggeredMechanism(
                code="P1_CHLORIDE_PITTING",
                priority="P1",
                effect="increase_pof",
                delta_logit=0.25,
                summary_ru=(
                    f"Риск локального хлоридного питтинга и пробоя плёнок "
                    f"(Cl⁻={cl:.0f} мг/л, Larson–Skold={larson_skold_idx:.1f}, WC={wc:.1f}%)."
                ),
            )
        )

    caco3_underdeposit = (
        ca is not None
        and ca >= 500.0
        and hco3 is not None
        and hco3 >= 500.0
        and ph is not None
        and ph >= 7.5
        and temp_c is not None
        and temp_c >= 60.0
    ) or (lsi_proxy is not None and lsi_proxy >= 13.5)
    if caco3_underdeposit:
        mechanisms.append(
            TriggeredMechanism(
                code="P1_CACO3_UNDERDEPOSIT",
                priority="P1",
                effect="warning",
                delta_logit=0.0,
                summary_ru=(
                    f"Высокая склонность к отложению CaCO₃ (LSI_proxy={lsi_proxy or 0.0:.2f}): "
                    f"возможна подплёночная коррозия, не засчитывается как защитная плёнка."
                ),
            )
        )

    # P1.3 Hydrodynamic erosion-corrosion & film stripping (v_sl_proxy × coarse kvch_bin).
    film_stripping_condition = (
        (v_sl_proxy is not None and v_sl_proxy >= 1.5)
        or (kvch_bin in {"high", "extreme"})
        or (kvch_bin == "moderate" and v_sl_proxy is not None and v_sl_proxy >= 1.0)
        or high_gas_velocity_flag
    )
    if wc is not None and v_sl_proxy is not None:
        if v_sl_proxy >= 1.5 and kvch_bin in {"high", "extreme"} and wc >= 30.0:
            d_er = 0.50 if (v_sl_proxy >= 2.0 and kvch_bin == "extreme") else 0.35
            delta_raw += d_er
            p1_local_or_erosion_flag = True
            mechanisms.append(
                TriggeredMechanism(
                    code="P1_EROSION_CORROSION",
                    priority="P1",
                    effect="increase_pof",
                    delta_logit=d_er,
                    summary_ru=(
                        f"Эрозионно-коррозионный срыв плёнки: v_sl={v_sl_proxy:.2f} м/с, "
                        f"абразив КВЧ={kvch_bin}, WC={wc:.1f}%."
                    ),
                )
            )
        elif v_sl_proxy >= 3.0 and wc >= 50.0:
            delta_raw += 0.25
            p1_local_or_erosion_flag = True
            mechanisms.append(
                TriggeredMechanism(
                    code="P1_HIGH_VELOCITY_FLOW",
                    priority="P1",
                    effect="increase_pof",
                    delta_logit=0.25,
                    summary_ru=f"Высокая скорость потока жидкости (v_sl={v_sl_proxy:.2f} м/с, WC={wc:.1f}%): срыв защитных слоёв.",
                )
            )

    # P2.3 Gas-abrasive erosion boost when high wellhead gas velocity coincides with high КВЧ.
    if high_gas_velocity_flag and kvch_bin in {"high", "extreme"}:
        delta_raw += 0.20
        p1_local_or_erosion_flag = True
        mechanisms.append(
            TriggeredMechanism(
                code="P2_GAS_ABRASIVE_EROSION",
                priority="P2",
                effect="increase_pof",
                delta_logit=0.20,
                summary_ru=(
                    f"Высокая газожидкостная скорость на устье (v_mix={v_mix_wh_proxy:.1f} м/с) "
                    f"при высоком абразиве (КВЧ={kvch_bin}): риск газоабразивного износа."
                ),
            )
        )

    # P1.4 Protective FeCO3 film damping (strict 6-condition fail-safe check).
    feco3_protection_applied = False
    if (
        h2s_confirmed_zero
        and not h2s_present
        and temp_c is not None
        and temp_c >= 70.0
        and ph is not None
        and ph >= 7.0
        and hco3 is not None
        and hco3 >= 300.0
        and pco2_res_bar is not None
        and 0.05 <= pco2_res_bar <= 2.0
        and cl is not None
        and cl < 10_000.0
        and ls_complete
        and larson_skold_idx is not None
        and larson_skold_idx < 5.0
        and v_sl_proxy is not None
        and v_sl_proxy <= 1.0
        and not film_stripping_condition
        and kvch_bin == "low"
    ):
        d_feco3 = -0.45 if temp_c >= 80.0 else -0.25
        delta_raw += d_feco3
        feco3_protection_applied = True
        mechanisms.append(
            TriggeredMechanism(
                code="P1_FECO3_PROTECTIVE_FILM",
                priority="P1",
                effect="dampen_pof",
                delta_logit=d_feco3,
                summary_ru=(
                    f"Условия формирования защитной плёнки FeCO₃ (T={temp_c:.0f} °C, pH={ph:.2f}, "
                    f"HCO₃⁻={hco3:.0f} мг/л, Cl⁻={cl:.0f} мг/л, LS={larson_skold_idx:.2f}, "
                    f"v_sl={v_sl_proxy:.2f} м/с, КВЧ=low, H₂S=0)."
                ),
            )
        )

    # P2.1 Wall thickness allowance + optional regression rate coupling.
    est_breakthrough_yr: float | None = None
    if wall_mm is not None and wall_mm > 0.0:
        if pred_rate_mm_yr is not None and math.isfinite(pred_rate_mm_yr) and pred_rate_mm_yr > 0.0:
            est_breakthrough_yr = wall_mm / max(float(pred_rate_mm_yr), 0.05)
            if p_ml >= yellow_threshold and est_breakthrough_yr < 0.75:
                delta_raw += 0.35
                rapid_through_wall_flag = True
                mechanisms.append(
                    TriggeredMechanism(
                        code="P2_RAPID_THROUGH_WALL",
                        priority="P2",
                        effect="increase_pof",
                        delta_logit=0.35,
                        summary_ru=(
                            f"Малый конструктивный запас стенки при активной коррозии "
                            f"(s={wall_mm:.1f} мм, прогноз CR={pred_rate_mm_yr:.2f} мм/год, "
                            f"индикатор пробоя≈{est_breakthrough_yr:.2f} г)."
                        ),
                    )
                )
        elif wall_mm <= 5.0 and (p_ml >= yellow_threshold or delta_raw > 0.0):
            delta_raw += 0.15
            mechanisms.append(
                TriggeredMechanism(
                    code="P2_THIN_WALL",
                    priority="P2",
                    effect="increase_pof",
                    delta_logit=0.15,
                    summary_ru=f"Тонкая стенка НКТ (s={wall_mm:.1f} мм ≤ 5.0 мм): сниженный коррозионный припуск.",
                )
            )

    # --- 7. Combine ML PoF + bounded physical delta_logit -> RBI risk matrix + P0 overrides ---
    delta_clipped = min(max(delta_raw, MIN_DELTA_LOGIT), MAX_DELTA_LOGIT)
    adjusted_pof = _sigmoid(_logit(p_ml) + delta_clipped)
    pof_zone = _ml_zone(adjusted_pof, yellow_threshold, red_threshold)

    # Guardrail 2 for FeCO3: confident ML 'red' (>= max(red_threshold, 0.70)) drops at most 1 step -> yellow, never green.
    if feco3_protection_applied and p_ml >= max(float(red_threshold), 0.70) and pof_zone == "green":
        pof_zone = "yellow"

    final_zone: RiskZone = _RBI_MATRIX[(pof_zone, cof_level)]

    # Secondary matrix escalations from expert spec.
    if pof_zone == "green" and cof_level == "high" and p1_local_or_erosion_flag:
        final_zone = _max_zone(final_zone, "yellow")
    if pof_zone == "red" and cof_level == "high" and rapid_through_wall_flag:
        final_zone = "critical"

    # Apply hard P0 safety overrides on top of the RBI matrix.
    risk_override_applied = False
    override_reason: str | None = None
    if p0_override == "critical":
        final_zone = "critical"
        risk_override_applied = True
        override_reason = "; ".join(override_reasons)
    elif p0_override == "red":
        if _ZONE_ORDER[final_zone] < _ZONE_ORDER["red"]:
            final_zone = "red"
            risk_override_applied = True
            override_reason = "; ".join(override_reasons)
        else:
            override_reason = "; ".join(override_reasons)

    recommendation = _build_recommendation(
        zone=final_zone,
        override_reason=override_reason,
        cof_level=cof_level,
        feco3_applied=feco3_protection_applied,
        mechanisms=mechanisms,
        warnings=warnings,
    )

    metrics: dict[str, float | str | None] = {
        "pco2_res_bar": _round_opt(pco2_res_bar, 4),
        "pco2_wh_bar": _round_opt(pco2_wh_bar, 4),
        "ph2s_res_bar": _round_opt(ph2s_res_bar, 5),
        "ph2s_wh_bar": _round_opt(ph2s_wh_bar, 5),
        "larson_skold_idx": _round_opt(larson_skold_idx, 3),
        "lsi_proxy": _round_opt(lsi_proxy, 3),
        "v_sl_proxy_ms": _round_opt(v_sl_proxy, 4),
        "v_mix_wh_proxy_ms": _round_opt(v_mix_wh_proxy, 3),
        "kvch_bin": kvch_bin,
        "worst_steel_grade": worst_steel,
        "top_steel_grade": top_steel,
        "steel_ssc_class": steel_ssc_class,
        "top_section_susceptible": top_susceptible,
        "wall_mm": _round_opt(wall_mm, 2),
        "effective_depth_m": _round_opt(effective_depth_m, 1),
        "q_oil_m3_day": _round_opt(q_oil_m3_day, 2),
        "est_breakthrough_yr": _round_opt(est_breakthrough_yr, 2),
        "pred_p90_mm_yr": _round_opt(pred_p90_mm_yr, 3),
    }

    return PhysicsAssessment(
        failure_risk_zone=final_zone,
        ml_risk_zone=ml_zone,
        risk_override_applied=risk_override_applied,
        override_reason=override_reason,
        prob_corrosion_ml=p_ml,
        physics_delta_logit=delta_clipped,
        adjusted_pof_score=adjusted_pof,
        feco3_protection_applied=feco3_protection_applied,
        cof_level=cof_level,
        cof_score=_COF_RANK[cof_level],
        cof_drivers=tuple(cof_drivers),
        physics_status=physics_status,
        missing_optional_inputs=tuple(missing_opt),
        data_quality_warnings=tuple(warnings),
        metrics=metrics,
        triggered_mechanisms=tuple(mechanisms),
        engineering_recommendation=recommendation,
    )


def evaluate_physics_batch(
    df_raw: pd.DataFrame,
    probs: np.ndarray | pd.Series,
    yellow_threshold: float,
    red_threshold: float,
    pred_rates: np.ndarray | pd.Series | None = None,
    pred_p90s: np.ndarray | pd.Series | None = None,
) -> list[PhysicsAssessment]:
    """Run evaluate_well_physics row-by-row over a DataFrame (preserving row order)."""
    n = len(df_raw)
    if len(probs) != n:
        raise ValueError(f"Length mismatch: df_raw has {n} rows, probs has {len(probs)}")

    # Strip strictly forbidden columns up front so they cannot be accessed even accidentally.
    allowed_cols = [c for c in df_raw.columns if c not in PHYSICS_FORBIDDEN_COLUMNS]
    records = df_raw.loc[:, allowed_cols].to_dict(orient="records")
    probs_arr = np.asarray(probs, dtype=float)
    rates_arr = np.asarray(pred_rates, dtype=float) if pred_rates is not None else None
    p90s_arr = np.asarray(pred_p90s, dtype=float) if pred_p90s is not None else None

    out: list[PhysicsAssessment] = []
    for i, rec in enumerate(records):
        rate_i = None if rates_arr is None or not math.isfinite(rates_arr[i]) else float(rates_arr[i])
        p90_i = None if p90s_arr is None or not math.isfinite(p90s_arr[i]) else float(p90s_arr[i])
        out.append(
            evaluate_well_physics(
                row=rec,
                prob_corrosion=float(probs_arr[i]),
                yellow_threshold=yellow_threshold,
                red_threshold=red_threshold,
                pred_rate_mm_yr=rate_i,
                pred_p90_mm_yr=p90_i,
            )
        )
    return out


def evaluate_physics_frame(
    df_raw: pd.DataFrame,
    pred_df: pd.DataFrame,
    yellow_threshold: float,
    red_threshold: float,
    reg_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a flat DataFrame of physical RBI outputs aligned with pred_df."""
    pred_rates = reg_df["pred_rate_mm_yr"] if (reg_df is not None and "pred_rate_mm_yr" in reg_df.columns) else None
    pred_p90s = reg_df["pred_p90_mm_yr"] if (reg_df is not None and "pred_p90_mm_yr" in reg_df.columns) else None

    assessments = evaluate_physics_batch(
        df_raw=df_raw,
        probs=pred_df["prob_corrosion"],
        yellow_threshold=yellow_threshold,
        red_threshold=red_threshold,
        pred_rates=pred_rates,
        pred_p90s=pred_p90s,
    )
    rows = []
    for a in assessments:
        rows.append(
            {
                "failure_risk_zone": a.failure_risk_zone,
                "ml_risk_zone": a.ml_risk_zone,
                "risk_override_applied": a.risk_override_applied,
                "override_reason": a.override_reason or "",
                "physics_delta_logit": round(a.physics_delta_logit, 4),
                "adjusted_pof_score": round(a.adjusted_pof_score, 6),
                "feco3_protection_applied": a.feco3_protection_applied,
                "cof_level": a.cof_level,
                "cof_score": a.cof_score,
                "cof_drivers": "; ".join(a.cof_drivers),
                "physics_status": a.physics_status,
                "missing_optional_inputs": "; ".join(a.missing_optional_inputs),
                "data_quality_warnings": "; ".join(a.data_quality_warnings),
                "triggered_mechanisms": "; ".join(m.code for m in a.triggered_mechanisms),
                "engineering_recommendation": a.engineering_recommendation,
            }
        )
    return pd.DataFrame(rows, index=pred_df.index)
