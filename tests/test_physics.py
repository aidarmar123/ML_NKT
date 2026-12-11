"""Automated pytest suite for the deterministic physical RBI risk layer (src/physics.py)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.data import (
    CA,
    CL,
    CO2,
    CO2_MOL,
    CO3,
    FLOW,
    HCO3,
    MG,
    NA_K,
    P_RES,
    P_WH,
    PH,
    SO4,
    TEMP,
    TUBING_DIAM,
    WATER_CUT,
    load_classification_split,
)
from src.physics import (
    GOR,
    H2S_MG,
    H2S_MOL,
    KVCH,
    PHYSICS_FORBIDDEN_COLUMNS,
    PUMP_DEPTH,
    STEEL_BOT,
    STEEL_MID,
    STEEL_TOP,
    WALL_THICKNESS,
    WATER_DENSITY,
    WELL_DEPTH,
    evaluate_physics_batch,
    evaluate_physics_frame,
    evaluate_well_physics,
)

YELLOW_THR = 0.2477
RED_THR = 0.3679


def _base_feco3_safe_well() -> dict:
    """Well satisfying all 6 strict FeCO3 protective-film conditions (low Cl, low v_sl, low КВЧ, H2S=0)."""
    return {
        CA: 150.0,
        MG: 50.0,
        NA_K: 1200.0,
        CL: 1000.0,
        SO4: 20.0,
        HCO3: 800.0,
        CO3: 10.0,
        PH: 7.6,
        TEMP: 85.0,
        P_WH: 15.0,
        P_RES: 100.0,
        CO2: 80.0,
        CO2_MOL: 0.5,  # pCO2_res ≈ 0.507 bar
        FLOW: 100.0,   # v_sl ≈ 0.38 m/s in 73mm tubing (d_in=0.062m)
        WATER_CUT: 75.0,
        TUBING_DIAM: "73",
        H2S_MOL: 0.0,
        H2S_MG: 0.0,
        KVCH: 40.0,    # low (<100)
        GOR: 50.0,
        WATER_DENSITY: 1008.0,
        WELL_DEPTH: 1400.0,
        PUMP_DEPTH: 1200.0,
        WALL_THICKNESS: 6.5,
        STEEL_TOP: "К",
        STEEL_MID: "К",
        STEEL_BOT: "К",
    }


def test_p0_h2s_ssc_critical_and_red_overrides():
    # 1. High-strength steel ('Л') + H2S -> CRITICAL override even when ML prob is 0.02
    row = _base_feco3_safe_well()
    row[H2S_MOL] = 0.3
    row[H2S_MG] = 25.0
    row[P_RES] = 200.0
    row[STEEL_TOP] = "Л"
    res = evaluate_well_physics(row, prob_corrosion=0.02, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res.failure_risk_zone == "critical"
    assert res.ml_risk_zone == "green"
    assert res.risk_override_applied is True
    assert res.cof_level == "catastrophic"
    assert res.feco3_protection_applied is False
    assert any(m.code == "P0_H2S_SSC_CRITICAL" for m in res.triggered_mechanisms)

    # 2. Sour-resistant steel ('L-80') in ISO 15156-2 Region 1-2 (~0.05 bar, moderate pH) ->
    #    NO PoF red override (barrier satisfied), HSE CoF raised -> controlled sour service (green/yellow, never false red)
    row_l80 = _base_feco3_safe_well()
    row_l80[H2S_MOL] = 0.05
    row_l80[H2S_MG] = 15.0
    row_l80[P_RES] = 100.0
    row_l80[STEEL_TOP] = "L-80"
    row_l80[STEEL_MID] = "L-80"
    row_l80[STEEL_BOT] = "L-80"
    res_l80 = evaluate_well_physics(row_l80, prob_corrosion=0.05, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_l80.failure_risk_zone in {"green", "yellow"}
    assert res_l80.risk_override_applied is False
    assert res_l80.cof_level in {"high", "catastrophic"}
    assert res_l80.feco3_protection_applied is False
    assert any(m.code == "P0_H2S_SOUR_CONTROLLED" for m in res_l80.triggered_mechanisms)

    # 2b. Non-sour carbon steel ('К') in same Region 1-2 -> RED override still enforced!
    row_k = dict(row_l80)
    row_k[STEEL_TOP] = "К"
    row_k[STEEL_MID] = "К"
    row_k[STEEL_BOT] = "К"
    res_k = evaluate_well_physics(row_k, prob_corrosion=0.05, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_k.failure_risk_zone == "red"
    assert res_k.risk_override_applied is True
    assert any(m.code == "P0_H2S_SOUR_RED" for m in res_k.triggered_mechanisms)

    # 3. Extreme pH2S >= 1.0 bar -> CRITICAL even on sour-resistant steel
    row_ext = dict(row_l80)
    row_ext[H2S_MOL] = 0.6
    row_ext[P_RES] = 250.0  # pH2S_res ≈ 1.52 bar
    res_ext = evaluate_well_physics(row_ext, prob_corrosion=0.05, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_ext.failure_risk_zone == "critical"
    assert res_ext.risk_override_applied is True


def test_p0_high_energy_wellhead_cof_and_stub_guard():
    # High wellhead pressure (>=100 atm) escalates CoF to catastrophic
    row = _base_feco3_safe_well()
    row[P_WH] = 150.0
    res_green = evaluate_well_physics(row, prob_corrosion=0.05, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_green.cof_level == "catastrophic"
    assert res_green.failure_risk_zone == "yellow"

    res_red = evaluate_well_physics(row, prob_corrosion=0.60, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_red.failure_risk_zone == "critical"

    # Stub P_wh <= 0.1 must be ignored with explicit warning
    row_stub = _base_feco3_safe_well()
    row_stub[P_WH] = 0.05
    res_stub = evaluate_well_physics(row_stub, prob_corrosion=0.10, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert "p_wh_placeholder_le_0.1" in res_stub.data_quality_warnings
    assert res_stub.metrics["pco2_wh_bar"] is None


def test_feco3_failsafe_no_pof_damping_and_localization_warning():
    # 1. Fail-safe policy: FeCO3 never artificially discounts ML PoF (delta_logit >= 0 always).
    #    When hot tubing cools at upper section (low Q -> T_wh_ramey < 60 C), emit localization warning.
    row = _base_feco3_safe_well()
    row[FLOW] = 20.0  # low rate -> strong upper-tubing cooling
    res = evaluate_well_physics(row, prob_corrosion=0.40, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res.feco3_protection_applied is False
    assert res.physics_delta_logit >= 0.0
    assert res.adjusted_pof_score >= 0.40 - 1e-9
    assert any(m.code == "P2_PARTIAL_FECO3_LOCALIZATION_RISK" for m in res.triggered_mechanisms)
    assert "неполной плёнки FeCO₃" in res.engineering_recommendation

    # 2. High Cl- and Larson-Skold -> chloride pitting active
    row_cl = _base_feco3_safe_well()
    row_cl[CL] = 24_000.0
    row_cl[HCO3] = 500.0
    res_cl = evaluate_well_physics(row_cl, prob_corrosion=0.40, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_cl.feco3_protection_applied is False
    assert any(m.code == "P1_CHLORIDE_PITTING" for m in res_cl.triggered_mechanisms)
    assert res_cl.physics_delta_logit > 0.0

    # 3. Missing КВЧ -> explicit warning
    row_no_kvch = _base_feco3_safe_well()
    del row_no_kvch[KVCH]
    res_no_kvch = evaluate_well_physics(row_no_kvch, prob_corrosion=0.40, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_no_kvch.feco3_protection_applied is False
    assert "abrasion_unchecked" in res_no_kvch.data_quality_warnings

    # 4. Missing H2S -> explicit warning
    row_no_h2s = _base_feco3_safe_well()
    del row_no_h2s[H2S_MOL]
    del row_no_h2s[H2S_MG]
    res_no_h2s = evaluate_well_physics(row_no_h2s, prob_corrosion=0.40, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_no_h2s.feco3_protection_applied is False
    assert "h2s_ssc_unchecked" in res_no_h2s.data_quality_warnings

    # 5. Erosion-corrosion + Salama abrasive flux: high velocity + high КВЧ increases PoF and emits flux warning
    row_er = _base_feco3_safe_well()
    row_er[FLOW] = 600.0   # v_sl ≈ 2.3 m/s
    row_er[KVCH] = 600.0   # extreme
    res_er = evaluate_well_physics(row_er, prob_corrosion=0.30, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_er.feco3_protection_applied is False
    assert any(m.code == "P1_EROSION_CORROSION" for m in res_er.triggered_mechanisms)
    assert any(m.code == "P2_ABRASIVE_SOLIDS_FLUX" for m in res_er.triggered_mechanisms)
    assert res_er.physics_delta_logit >= 0.50

    # 6. High water-cut (WC=99%) still computes valid v_mix_wh_proxy & API RP 14E ratio (no None dropout)
    row_wc99 = _base_feco3_safe_well()
    row_wc99[WATER_CUT] = 99.0
    row_wc99[FLOW] = 400.0
    res_wc99 = evaluate_well_physics(row_wc99, prob_corrosion=0.25, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_wc99.metrics["v_mix_wh_proxy_ms"] is not None and res_wc99.metrics["v_mix_wh_proxy_ms"] > 1.0
    assert res_wc99.metrics["v_mix_to_ve_ratio"] is not None
    assert res_wc99.metrics["ph_in_situ_res"] is not None
    assert res_wc99.metrics["cr_mech_mm_yr"] is not None


def test_kvch_rounding_invariance():
    """Decimal precision of КВЧ must have zero effect on PhysicsAssessment (Rounding Audit)."""
    r1 = _base_feco3_safe_well()
    r2 = _base_feco3_safe_well()
    r1[KVCH] = 120.0
    r2[KVCH] = 120.3749
    a1 = evaluate_well_physics(r1, prob_corrosion=0.33, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    a2 = evaluate_well_physics(r2, prob_corrosion=0.33, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert a1 == a2


def test_anti_leakage_forbidden_columns_ignored():
    """Mutating any forbidden/leakage column (Feобщ, ННО, Отказы, etc.) changes nothing."""
    base = _base_feco3_safe_well()
    polluted = dict(base)
    for idx, col in enumerate(sorted(PHYSICS_FORBIDDEN_COLUMNS)):
        polluted[col] = 99999.0 + idx

    a_clean = evaluate_well_physics(base, prob_corrosion=0.35, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    a_polluted = evaluate_well_physics(polluted, prob_corrosion=0.35, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert a_clean == a_polluted

    # Also verify batch path strips forbidden columns
    df_clean = pd.DataFrame([base])
    df_polluted = pd.DataFrame([polluted])
    b_clean = evaluate_physics_batch(df_clean, np.array([0.35]), YELLOW_THR, RED_THR)
    b_polluted = evaluate_physics_batch(df_polluted, np.array([0.35]), YELLOW_THR, RED_THR)
    assert b_clean == b_polluted


def test_wall_thickness_and_regression_coupling():
    row = _base_feco3_safe_well()
    row[WALL_THICKNESS] = 4.5
    row[KVCH] = 150.0  # avoid FeCO3 damping to isolate wall effect

    # With fast predicted corrosion rate -> est_breakthrough_yr = 4.5 / 9.0 = 0.5 yr < 0.75
    res_reg = evaluate_well_physics(
        row, prob_corrosion=0.40, yellow_threshold=YELLOW_THR, red_threshold=RED_THR, pred_rate_mm_yr=9.0
    )
    assert any(m.code == "P2_RAPID_THROUGH_WALL" for m in res_reg.triggered_mechanisms)
    assert res_reg.metrics["est_breakthrough_yr"] == 0.5

    # Without regression -> thin wall penalty (+0.15)
    res_no_reg = evaluate_well_physics(
        row, prob_corrosion=0.40, yellow_threshold=YELLOW_THR, red_threshold=RED_THR
    )
    assert any(m.code == "P2_THIN_WALL" for m in res_no_reg.triggered_mechanisms)


def test_graceful_degradation_on_real_classification_and_splits():
    # 1. Minimal 18-column classification test set -> minimal_cls_only, zero crashes
    X_test, _, _ = load_classification_split("test")
    pred_df = pd.DataFrame({"prob_corrosion": np.full(len(X_test), 0.30)})
    phys_min = evaluate_physics_frame(X_test, pred_df, YELLOW_THR, RED_THR)
    assert len(phys_min) == len(X_test)
    assert (phys_min["physics_status"] == "minimal_cls_only").all()
    assert (~phys_min["feco3_protection_applied"]).all()
    assert set(phys_min["failure_risk_zone"]).issubset({"critical", "red", "yellow", "green"})

    # 2. Full 1,059 rows across train/validation/test raw splits (with real edge cases: "комб.", P_wh=0.01, pump>well)
    raw_all = pd.concat(
        [pd.read_csv(f"data/splits/{p}.csv", encoding="utf-8-sig") for p in ("train", "validation", "test")],
        ignore_index=True,
    )
    probs = np.full(len(raw_all), 0.20)
    assessments = evaluate_physics_batch(raw_all, probs, YELLOW_THR, RED_THR)
    assert len(assessments) == 1059
    for a in assessments:
        assert math.isfinite(a.adjusted_pof_score) and 0.0 <= a.adjusted_pof_score <= 1.0
        assert a.failure_risk_zone in {"critical", "red", "yellow", "green"}
        assert a.cof_level in {"low", "medium", "high", "catastrophic"}

    # Verify known data anomalies were caught cleanly without crashing
    all_warnings = {w for a in assessments for w in a.data_quality_warnings}
    assert "p_wh_placeholder_le_0.1" in all_warnings
    assert "p_res_missing" in all_warnings
    assert "wall_thickness_combined_or_invalid" in all_warnings
    assert "pump_depth_exceeds_well_depth" in all_warnings
    assert "tubing_diam_combined_or_unknown" in all_warnings


def test_p0_h2s_low_water_cut_does_not_cancel_override():
    """WC < 5% (oil-wetting assumption) must NEVER weaken or cancel P0.1 H2S/SSC override."""
    row = _base_feco3_safe_well()
    row[WATER_CUT] = 0.5
    row[H2S_MOL] = 0.03
    row[H2S_MG] = 20.0
    row[P_RES] = 200.0
    row[STEEL_TOP] = "Л"
    res = evaluate_well_physics(row, prob_corrosion=0.01, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res.failure_risk_zone == "critical"
    assert res.risk_override_applied is True
    assert res.feco3_protection_applied is False
    assert "h2s_low_wc_condensation_ssc_risk" in res.data_quality_warnings
    assert "НЕ снимает риск SSC" in res.engineering_recommendation


def test_p1_partial_ion_handling():
    """Verify physically sound partial-ion behavior for Larson-Skold and LSI."""
    # 1. CO32- missing at pH < 8.3 -> safely assumed 0, LS computed
    r_co3_low = _base_feco3_safe_well()
    r_co3_low[CO3] = np.nan
    res1 = evaluate_well_physics(r_co3_low, prob_corrosion=0.40, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert "co3_assumed_zero_low_ph" in res1.data_quality_warnings
    assert res1.metrics["larson_skold_idx"] is not None
    assert res1.feco3_protection_applied is False

    # 2. CO32- missing at pH >= 8.3 -> warning
    r_co3_hi = _base_feco3_safe_well()
    r_co3_hi[PH] = 8.6
    r_co3_hi[CO3] = np.nan
    res2 = evaluate_well_physics(r_co3_hi, prob_corrosion=0.40, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert "co3_missing_high_ph" in res2.data_quality_warnings
    assert res2.feco3_protection_applied is False

    # 3. SO42- missing with high Cl- -> lower-bound LS_min still triggers pitting
    r_so4_pit = _base_feco3_safe_well()
    r_so4_pit[CL] = 24_000.0
    r_so4_pit[HCO3] = 500.0
    r_so4_pit[SO4] = np.nan
    res3 = evaluate_well_physics(r_so4_pit, prob_corrosion=0.35, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert "so4_missing_ls_lower_bound" in res3.data_quality_warnings
    assert any(m.code == "P1_CHLORIDE_PITTING" for m in res3.triggered_mechanisms)

    # 4. SO42- missing on otherwise FeCO3-safe well -> fail-safe blocks FeCO3
    r_so4_safe = _base_feco3_safe_well()
    r_so4_safe[SO4] = np.nan
    res4 = evaluate_well_physics(r_so4_safe, prob_corrosion=0.40, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert "so4_missing_ls_lower_bound" in res4.data_quality_warnings
    assert res4.feco3_protection_applied is False

    # 5. Cl- or Ca2+ missing -> NaN + warnings + fail-safe
    r_no_cl = _base_feco3_safe_well()
    r_no_cl[CL] = np.nan
    r_no_cl[CA] = np.nan
    res5 = evaluate_well_physics(r_no_cl, prob_corrosion=0.40, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res5.metrics["larson_skold_idx"] is None
    assert res5.metrics["lsi_proxy"] is None
    assert "ls_incomplete_ions" in res5.data_quality_warnings
    assert "lsi_incomplete_ions" in res5.data_quality_warnings
    assert res5.feco3_protection_applied is False


def test_p2_sub_atmospheric_gauge_guard_and_p02_vs_p23_orthogonality():
    # Sub-atmospheric gauge P_wh (0.2 atm) uses P_abs = P_wh + 1.0 -> no 1/0.2 blow-up
    r_low_p = _base_feco3_safe_well()
    r_low_p[P_WH] = 0.2
    r_low_p[WATER_CUT] = 15.0
    r_low_p[FLOW] = 45.0
    r_low_p[GOR] = 130.0
    res_low = evaluate_well_physics(r_low_p, prob_corrosion=0.10, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert "p_wh_sub_atmospheric_gauge_assumed" in res_low.data_quality_warnings
    assert res_low.metrics["v_mix_wh_proxy_ms"] is not None
    assert res_low.metrics["v_mix_wh_proxy_ms"] < 25.0

    # High P_wh (350 atm) -> P0.2 catastrophic CoF, but compressed gas has low v_mix (<2 m/s)
    r_hi_p = _base_feco3_safe_well()
    r_hi_p[P_WH] = 350.0
    r_hi_p[GOR] = 1500.0
    r_hi_p[WATER_CUT] = 60.0
    res_hi = evaluate_well_physics(r_hi_p, prob_corrosion=0.50, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_hi.cof_level == "catastrophic"
    assert any(m.code == "P0_HIGH_PRESSURE_COF" for m in res_hi.triggered_mechanisms)
    assert res_hi.metrics["v_mix_wh_proxy_ms"] is not None and res_hi.metrics["v_mix_wh_proxy_ms"] < 2.0

    # Moderate P_wh (20 atm) + huge GOR (25000) -> NOT P0.2, but high v_mix >= 10 m/s blocks FeCO3
    r_exp = _base_feco3_safe_well()
    r_exp[P_WH] = 20.0
    r_exp[GOR] = 25_000.0
    r_exp[WATER_CUT] = 10.0
    res_exp = evaluate_well_physics(r_exp, prob_corrosion=0.40, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert not any(m.code == "P0_HIGH_PRESSURE_COF" for m in res_exp.triggered_mechanisms)
    assert res_exp.metrics["v_mix_wh_proxy_ms"] is not None and res_exp.metrics["v_mix_wh_proxy_ms"] >= 10.0
    assert res_exp.feco3_protection_applied is False


def test_p2_srb_mic_warning_and_zero_pof_shift():
    # Cold well with SO4 >= 50 mg/L -> SRB warning with delta_logit=0 and recommendation
    row = _base_feco3_safe_well()
    row[TEMP] = 25.0
    row[SO4] = 80.0
    res = evaluate_well_physics(row, prob_corrosion=0.20, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    srb = [m for m in res.triggered_mechanisms if m.code == "P2_SRB_MIC_RISK"]
    assert len(srb) == 1
    assert srb[0].effect == "warning" and srb[0].delta_logit == 0.0
    assert math.isclose(res.physics_delta_logit, 0.0, abs_tol=1e-9)
    assert "СВБ" in res.engineering_recommendation

    # Hot well (T > 60 °C) -> mesophilic SRB warning must not trigger
    row_hot = dict(row)
    row_hot[TEMP] = 75.0
    res_hot = evaluate_well_physics(row_hot, prob_corrosion=0.20, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert not any(m.code == "P2_SRB_MIC_RISK" for m in res_hot.triggered_mechanisms)


def test_acid_gas_co2_h2s_regime_ratio():
    # Zero H2S -> None
    r0 = _base_feco3_safe_well()
    res0 = evaluate_well_physics(r0, prob_corrosion=0.20, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res0.metrics["co2_h2s_ratio"] is None
    assert res0.metrics["acid_gas_regime"] is None

    # Ratio > 500 -> co2_dominated
    r_co2 = _base_feco3_safe_well()
    r_co2[CO2_MOL] = 2.0
    r_co2[H2S_MOL] = 0.002  # ratio = 1000
    res_co2 = evaluate_well_physics(r_co2, prob_corrosion=0.20, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_co2.metrics["co2_h2s_ratio"] == 1000.0
    assert res_co2.metrics["acid_gas_regime"] == "co2_dominated"

    # Ratio in [20, 500] -> mixed_co2_h2s
    r_mix = _base_feco3_safe_well()
    r_mix[CO2_MOL] = 1.0
    r_mix[H2S_MOL] = 0.01  # ratio = 100
    res_mix = evaluate_well_physics(r_mix, prob_corrosion=0.20, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_mix.metrics["co2_h2s_ratio"] == 100.0
    assert res_mix.metrics["acid_gas_regime"] == "mixed_co2_h2s"

    # Ratio < 20 -> h2s_dominated
    r_h2s = _base_feco3_safe_well()
    r_h2s[CO2_MOL] = 0.5
    r_h2s[H2S_MOL] = 0.1  # ratio = 5
    res_h2s = evaluate_well_physics(r_h2s, prob_corrosion=0.20, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert res_h2s.metrics["co2_h2s_ratio"] == 5.0
    assert res_h2s.metrics["acid_gas_regime"] == "h2s_dominated"


def test_chloride_pitting_temperature_differentiation():
    def _pit_well(temp_val):
        r = _base_feco3_safe_well()
        r[CL] = 24_000.0
        r[HCO3] = 500.0
        r[TEMP] = temp_val
        r[CO2_MOL] = 0.05  # avoid severe CO2 overlap
        return r

    res_hot = evaluate_well_physics(_pit_well(80.0), prob_corrosion=0.30, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    res_cold = evaluate_well_physics(_pit_well(20.0), prob_corrosion=0.30, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    res_na = evaluate_well_physics(_pit_well(np.nan), prob_corrosion=0.30, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)

    m_hot = next(m for m in res_hot.triggered_mechanisms if m.code == "P1_CHLORIDE_PITTING")
    m_cold = next(m for m in res_cold.triggered_mechanisms if m.code == "P1_CHLORIDE_PITTING")
    m_na = next(m for m in res_na.triggered_mechanisms if m.code == "P1_CHLORIDE_PITTING")
    assert math.isclose(m_hot.delta_logit, 0.25, abs_tol=1e-9)
    assert math.isclose(m_cold.delta_logit, 0.15, abs_tol=1e-9)
    assert math.isclose(m_na.delta_logit, 0.25, abs_tol=1e-9)


def test_mixed_steel_grades_warning_and_rel_pump_depth():
    # Uniform steel + valid depths
    r_uni = _base_feco3_safe_well()
    r_uni[TEMP] = 40.0  # disable FeCO3 so delta_logit stays 0
    res_uni = evaluate_well_physics(r_uni, prob_corrosion=0.25, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert "mixed_steel_grades" not in res_uni.data_quality_warnings
    assert math.isclose(res_uni.metrics["rel_pump_depth"], 1200.0 / 1400.0, abs_tol=1e-4)

    # Mixed carbon steels -> informational warning only, zero PoF shift
    r_mix = dict(r_uni)
    r_mix[STEEL_TOP] = "Е"
    r_mix[STEEL_BOT] = "К"
    res_mix = evaluate_well_physics(r_mix, prob_corrosion=0.25, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert "mixed_steel_grades" in res_mix.data_quality_warnings
    assert math.isclose(res_mix.physics_delta_logit, res_uni.physics_delta_logit, abs_tol=1e-9)

    # Anomalous pump_depth > well_depth -> rel_pump_depth guarded to None
    r_anom = dict(r_uni)
    r_anom[PUMP_DEPTH] = 1600.0
    r_anom[WELL_DEPTH] = 1400.0
    res_anom = evaluate_well_physics(r_anom, prob_corrosion=0.25, yellow_threshold=YELLOW_THR, red_threshold=RED_THR)
    assert "pump_depth_exceeds_well_depth" in res_anom.data_quality_warnings
    assert res_anom.metrics["rel_pump_depth"] is None

