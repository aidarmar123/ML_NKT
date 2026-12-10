"""Shared brine thermodynamics, CO2/H2S speciation, and mechanistic corrosion helpers for ML_NKT.

Pure NumPy/math formulas reused across src/physics.py, src/features.py, and src/regression/features.py.
References:
- NORSOK Standard M-506 (Rev. 3, 2017): CO2 fugacity, Kt(T), shear, and pH factor.
- Oddo J. E., Tomson M. B. (1982, 1994): in-situ brine pH and CaCO3 saturation index SI.
- Sechenov salting-out correction (Fang et al. 2006; Duan & Sun 2003).
- Ramey H. J. (1962): simplified wellbore temperature drop profile.
- API RP 14E & Salama (2000): multiphase erosional velocity and coarse solids flux.
"""

from __future__ import annotations

import numpy as np

ATM_TO_BAR = 1.01325
BAR_TO_PSI = 14.503773773
_KT_TEMP_C = np.array([5.0, 15.0, 20.0, 40.0, 60.0, 80.0, 90.0, 120.0, 150.0], dtype=float)
_KT_VALS = np.array([0.42, 1.59, 4.762, 8.927, 10.695, 9.949, 6.250, 7.770, 5.203], dtype=float)


def ionic_strength_and_cbe(
    ca: np.ndarray,
    mg: np.ndarray,
    nak: np.ndarray,
    cl: np.ndarray,
    so4: np.ndarray,
    hco3: np.ndarray,
    co3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute brine ionic strength I [mol/L] and Charge Balance Error CBE in [-1, 1]."""
    ca_a = np.asarray(ca, dtype=float)
    mg_a = np.asarray(mg, dtype=float)
    nak_a = np.asarray(nak, dtype=float)
    cl_a = np.asarray(cl, dtype=float)
    so4_a = np.asarray(so4, dtype=float)
    hco3_a = np.asarray(hco3, dtype=float)
    co3_a = np.asarray(co3, dtype=float)

    valid = (
        np.isfinite(ca_a) & (ca_a >= 0.0)
        & np.isfinite(mg_a) & (mg_a >= 0.0)
        & np.isfinite(nak_a) & (nak_a >= 0.0)
        & np.isfinite(cl_a) & (cl_a >= 0.0)
        & np.isfinite(so4_a) & (so4_a >= 0.0)
        & np.isfinite(hco3_a) & (hco3_a >= 0.0)
        & np.isfinite(co3_a) & (co3_a >= 0.0)
    )
    I = 0.5e-3 * (
        4.0 * ca_a / 40.078
        + 4.0 * mg_a / 24.305
        + nak_a / 23.0
        + cl_a / 35.453
        + 4.0 * so4_a / 96.06
        + hco3_a / 61.017
        + 4.0 * co3_a / 60.009
    )
    eq_cat = 2.0 * ca_a / 40.078 + 2.0 * mg_a / 24.305 + nak_a / 23.0
    eq_an = cl_a / 35.453 + 2.0 * so4_a / 96.06 + hco3_a / 61.017 + 2.0 * co3_a / 60.009
    denom = eq_cat + eq_an
    cbe = np.where(valid & (denom > 1e-9), (eq_cat - eq_an) / np.where(denom > 1e-9, denom, 1.0), np.nan)
    return np.where(valid, I, np.nan), cbe


def p_h2o_sat_bar(temp_c: np.ndarray) -> np.ndarray:
    """Water vapor saturation pressure [bar] via Antoine equation (0-200 °C)."""
    t = np.clip(np.asarray(temp_c, dtype=float), 0.0, 200.0)
    a = np.where(t <= 100.0, 8.07131, 8.14019)
    b = np.where(t <= 100.0, 1730.63, 1810.94)
    c = np.where(t <= 100.0, 233.426, 244.485)
    return (10.0 ** (a - b / (c + t))) * (ATM_TO_BAR / 760.0)


def norsok_co2_fugacity(p_bar: np.ndarray, temp_c: np.ndarray, co2_mol_pct: np.ndarray) -> np.ndarray:
    """NORSOK M-506:2017 CO2 fugacity [bar] with 250 bar fugacity cap and water-vapor subtraction."""
    p = np.asarray(p_bar, dtype=float)
    t = np.asarray(temp_c, dtype=float)
    y = np.asarray(co2_mol_pct, dtype=float)
    valid = np.isfinite(p) & (p > 0.0) & np.isfinite(t) & (t > -200.0) & np.isfinite(y) & (y >= 0.0)
    p_safe = np.where(valid, p, 1.0)
    t_safe = np.where(valid, t, 25.0)
    y_safe = np.where(valid, y, 0.0)
    tk = np.maximum(t_safe + 273.15, 1.0)
    p_eff = np.minimum(p_safe, 250.0)
    phi = 10.0 ** (p_eff * (0.0031 - 1.4 / tk))
    p_dry = np.maximum(p_safe - p_h2o_sat_bar(t_safe), 0.1 * p_safe)
    out = phi * p_dry * (y_safe / 100.0)
    return np.where(valid, out, np.nan)


def ramey_wellhead_temp(temp_res_c: np.ndarray, pump_depth_m: np.ndarray, q_liq_m3d: np.ndarray) -> np.ndarray:
    """Simplified Ramey (1962) wellhead temperature [°C] along tubing of length pump_depth_m."""
    t_res = np.asarray(temp_res_c, dtype=float)
    h = np.asarray(pump_depth_m, dtype=float)
    q = np.asarray(q_liq_m3d, dtype=float)
    valid = np.isfinite(t_res) & np.isfinite(h) & (h >= 0.0) & np.isfinite(q) & (q >= 0.0)
    t_s = np.where(valid, t_res, 25.0)
    h_s = np.where(valid, h, 0.0)
    q_s = np.where(valid, q, 1.0)
    t_surf = np.minimum(15.0, t_s)
    t_wh = t_surf + (t_s - t_surf) * np.exp(-h_s / np.maximum(25.0 * q_s, 1.0))
    return np.where(valid, t_wh, np.nan)


def oddo_tomson_ph_and_si(
    temp_c: np.ndarray,
    p_bar: np.ndarray,
    ionic_strength: np.ndarray,
    hco3_mg_l: np.ndarray,
    ca_mg_l: np.ndarray,
    f_co2_bar: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Oddo & Tomson (1982, 1994) in-situ brine pH and CaCO3 saturation index SI."""
    t = np.asarray(temp_c, dtype=float)
    p = np.asarray(p_bar, dtype=float)
    I = np.asarray(ionic_strength, dtype=float)
    hco3 = np.asarray(hco3_mg_l, dtype=float)
    ca = np.asarray(ca_mg_l, dtype=float)
    fco2 = np.asarray(f_co2_bar, dtype=float)

    base_ok = (
        np.isfinite(t) & np.isfinite(p) & (p > 0.0)
        & np.isfinite(I) & (I >= 0.0)
        & np.isfinite(fco2) & (fco2 > 0.0)
        & np.isfinite(hco3) & (hco3 >= 0.0)
    )
    t_f = 1.8 * np.where(base_ok, t, 25.0) + 32.0
    I_c = np.clip(np.where(base_ok, I, 0.5), 0.0, 4.5)
    f_psi = np.maximum(np.where(base_ok, fco2, 0.1) * BAR_TO_PSI, 1e-5)
    p_psi = np.minimum(np.where(base_ok, p, 10.0) * BAR_TO_PSI, 15000.0)
    hco3_m = np.maximum(np.where(base_ok, hco3, 100.0) / 61017.0, 1e-6)

    ph_is = np.clip(
        np.log10(hco3_m / f_psi)
        + 8.68
        + 4.05e-3 * t_f
        + 4.58e-7 * (t_f ** 2)
        - 3.07e-5 * p_psi
        - 0.477 * np.sqrt(I_c)
        + 0.193 * I_c,
        3.0,
        9.0,
    )
    ph_out = np.where(base_ok, ph_is, np.nan)

    si_ok = base_ok & np.isfinite(ca) & (ca >= 0.0)
    ca_m = np.maximum(np.where(si_ok, ca, 100.0) / 40078.0, 1e-6)
    si_val = (
        np.log10(ca_m * (hco3_m ** 2) / f_psi)
        + 5.89
        + 1.549e-2 * t_f
        - 4.26e-6 * (t_f ** 2)
        - 7.44e-5 * p_psi
        - 2.526 * np.sqrt(I_c)
        + 0.920 * I_c
    )
    si_out = np.where(si_ok, si_val, np.nan)
    return ph_out, si_out


def mechanistic_co2_rate(
    temp_c: np.ndarray,
    f_co2_bar: np.ndarray,
    ph_in_situ: np.ndarray,
    ionic_strength: np.ndarray,
    tau_w_pa: np.ndarray | float = 5.0,
) -> np.ndarray:
    """NORSOK M-506 + Sechenov salting-out mechanistic CO2 corrosion rate [mm/yr]."""
    t = np.asarray(temp_c, dtype=float)
    fco2 = np.asarray(f_co2_bar, dtype=float)
    ph = np.asarray(ph_in_situ, dtype=float)
    I = np.asarray(ionic_strength, dtype=float)
    tau = np.asarray(tau_w_pa, dtype=float)

    valid = np.isfinite(t) & np.isfinite(fco2) & (fco2 >= 0.0) & np.isfinite(ph) & np.isfinite(I)
    t_s = np.where(valid, t, 25.0)
    f_s = np.maximum(np.where(valid, fco2, 1e-4), 1e-4)
    ph_s = np.where(valid, ph, 6.0)
    I_c = np.clip(np.where(valid, I, 0.5), 0.0, 4.5)
    tau_s = np.where(np.isfinite(tau), np.maximum(tau, 1.0), 5.0)

    kt = np.interp(t_s, _KT_TEMP_C, _KT_VALS)
    f_ph = np.clip(10.0 ** (-0.52 * (ph_s - 4.6)), 0.05, 6.0)
    f_salt = 10.0 ** (-0.105 * I_c)
    shear_exp = 0.146 + 0.0324 * np.log10(f_s)
    cr = kt * (f_s ** 0.62) * ((tau_s / 19.0) ** shear_exp) * f_ph * f_salt
    return np.where(valid, np.maximum(cr, 1e-4), np.nan)


def h2s_molecular_fraction(ph_eff: float, temp_c: float | None = None) -> float:
    """Fraction alpha0 of dissolved sulfide present as molecular H2S(aq) vs HS-."""
    t = 25.0 if (temp_c is None or not np.isfinite(temp_c)) else float(temp_c)
    pk1 = 7.05 - 0.011 * (t - 25.0)
    return float(1.0 / (1.0 + 10.0 ** (float(ph_eff) - pk1)))


def emulsion_water_wetting(wc_pct: np.ndarray, v_sl_ms: np.ndarray) -> np.ndarray:
    """Smooth emulsion inversion water-wetting factor in (0, 1)."""
    wc = np.asarray(wc_pct, dtype=float)
    v = np.asarray(v_sl_ms, dtype=float)
    wc_crit = np.where(
        np.isfinite(v) & (v > 1.0),
        45.0,
        np.where(np.isfinite(v) & (v < 0.3), 25.0, 35.0),
    )
    out = 1.0 / (1.0 + np.exp(-np.clip((wc - wc_crit) / 8.0, -30.0, 30.0)))
    return np.where(np.isfinite(wc), out, np.nan)
