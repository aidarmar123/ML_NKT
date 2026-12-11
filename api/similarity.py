"""Reference-database similar-well search engine (section 7.3).

Uses 15 pre-diagnostic physical-chemical features (log1p for skewed positive quantities +
StandardScaler z-normalization) and bounded RMSD similarity:
    S(x_i, x_j) = 1 / (1 + sqrt(mean((z_i - z_j)^2))) in (0, 1].
Calibrated threshold S >= 0.70 (70%): 86.3% coverage across 1 059 reference records,
median 17 analogs, 74.4% top-5 corrosion-label concordance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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
    NUMERIC_FEATURES,
    P_RES,
    P_WH,
    PH,
    SO4,
    TARGET,
    TEMP,
    WATER_CUT,
    WATER_FLOW,
    WELL,
)

ROOT = Path(__file__).resolve().parents[1]
SIMILARITY_THRESHOLD = 0.70
SIMILARITY_METHOD_RU = (
    "Стандартизованное RMSD-сходство S = 1/(1+RMSD) по 15 физ.-хим. параметрам "
    "(log1p + z-нормировка, порог ≥ 70%)"
)

_LINEAR_FEATURES: frozenset[str] = frozenset({PH, WATER_CUT, TEMP})
_SHORT_LABELS: dict[str, tuple[str, str]] = {
    CA: ("Ca²⁺", "мг/л"),
    MG: ("Mg²⁺", "мг/л"),
    NA_K: ("Na⁺+K⁺", "мг/л"),
    CL: ("Cl⁻", "мг/л"),
    SO4: ("SO₄²⁻", "мг/л"),
    HCO3: ("HCO₃⁻", "мг/л"),
    CO3: ("CO₃²⁻", "мг/л"),
    PH: ("pH воды", ""),
    WATER_CUT: ("Обводнённость", "%"),
    FLOW: ("Дебит жидкости", "м³/сут"),
    WATER_FLOW: ("Дебит воды", "м³/сут"),
    TEMP: ("T пластовая", "°C"),
    P_WH: ("P на устье", "атм"),
    P_RES: ("P пластовое", "атм"),
    CO2: ("CO₂", "мг/л"),
    CO2_MOL: ("CO₂ газ", "% мол."),
}

_SPLIT_LABELS: dict[str, str] = {
    "train": "обучение",
    "validation": "валидация",
    "test": "тест",
}


def _fmt_val(col: str, val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "н/д"
    if col in (PH, CO2_MOL):
        return f"{val:.2f}"
    if col in (WATER_CUT, TEMP, P_WH, P_RES, FLOW, WATER_FLOW):
        return f"{val:.1f}"
    return f"{val:.0f}"


class SimilarWellIndex:
    """In-memory vectorized index over the 1 059-row reference splits database."""

    def __init__(self, data_dir: Path = ROOT / "data" / "splits") -> None:
        self.data_dir = data_dir
        self.loaded = False
        self.error: str | None = None
        self.feature_cols: tuple[str, ...] = tuple(NUMERIC_FEATURES)
        self.medians_: np.ndarray = np.zeros(len(self.feature_cols), dtype=float)
        self.means_: np.ndarray = np.zeros(len(self.feature_cols), dtype=float)
        self.stds_: np.ndarray = np.ones(len(self.feature_cols), dtype=float)
        self.Z_ref_: np.ndarray = np.empty((0, len(self.feature_cols)), dtype=float)
        self.raw_ref_: np.ndarray = np.empty((0, len(self.feature_cols)), dtype=float)
        self.wells_: np.ndarray = np.empty(0, dtype=object)
        self.fields_: np.ndarray = np.empty(0, dtype=object)
        self.splits_: np.ndarray = np.empty(0, dtype=object)
        self.fact_corr_: np.ndarray = np.empty(0, dtype=float)
        self.rates_: np.ndarray = np.empty(0, dtype=float)

    def _extract_matrix(self, df: pd.DataFrame) -> np.ndarray:
        cols_out = []
        for col in self.feature_cols:
            if col == WATER_FLOW and col not in df.columns:
                flow_s = pd.to_numeric(df.get(FLOW), errors="coerce")
                wc_s = pd.to_numeric(df.get(WATER_CUT), errors="coerce")
                s = flow_s * wc_s / 100.0
            else:
                s = pd.to_numeric(df.get(col), errors="coerce")
            cols_out.append(s.to_numpy(dtype=float))
        return np.column_stack(cols_out)

    def _transform_matrix(self, raw_mat: np.ndarray) -> np.ndarray:
        arr = raw_mat.copy()
        for j, col in enumerate(self.feature_cols):
            nan_mask = ~np.isfinite(arr[:, j])
            if nan_mask.any():
                arr[nan_mask, j] = self.medians_[j]
            if col not in _LINEAR_FEATURES:
                arr[:, j] = np.log1p(np.maximum(arr[:, j], 0.0))
        return (arr - self.means_) / self.stds_

    def load(self) -> None:
        frames: list[pd.DataFrame] = []
        for part in ("train", "validation", "test"):
            p = self.data_dir / f"{part}.csv"
            if p.exists():
                df_p = pd.read_csv(p, encoding="utf-8-sig")
                df_p["_split"] = part
                frames.append(df_p)
        if not frames:
            self.loaded = False
            self.error = f"Эталонная база не найдена в {self.data_dir}"
            return

        full = pd.concat(frames, ignore_index=True)
        raw_mat = self._extract_matrix(full)
        meds = np.nanmedian(raw_mat, axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0)
        self.medians_ = meds

        # Fit scaler on transformed reference matrix
        arr = raw_mat.copy()
        for j, col in enumerate(self.feature_cols):
            nan_mask = ~np.isfinite(arr[:, j])
            if nan_mask.any():
                arr[nan_mask, j] = self.medians_[j]
            if col not in _LINEAR_FEATURES:
                arr[:, j] = np.log1p(np.maximum(arr[:, j], 0.0))
        self.means_ = np.mean(arr, axis=0)
        stds = np.std(arr, axis=0, ddof=0)
        self.stds_ = np.where(stds > 1e-9, stds, 1.0)
        self.Z_ref_ = (arr - self.means_) / self.stds_
        self.raw_ref_ = raw_mat

        self.wells_ = full[WELL].fillna("").astype(str).str.strip().to_numpy()
        self.fields_ = full["Месторождение"].fillna("—").astype(str).str.strip().to_numpy()
        self.splits_ = full["_split"].astype(str).to_numpy()
        self.fact_corr_ = pd.to_numeric(full.get(TARGET), errors="coerce").to_numpy(dtype=float)
        self.rates_ = pd.to_numeric(
            full.get("Зафиксированная скорость коррозии, мм/год"), errors="coerce"
        ).to_numpy(dtype=float)
        self.loaded = True
        self.error = None

    def query_batch(
        self,
        X_cls: pd.DataFrame,
        wells: pd.Series,
        top_k: int = 5,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> list[dict[str, Any]]:
        """Vectorized similar-well lookup for every row in X_cls."""
        if not self.loaded:
            self.load()
        if not self.loaded or len(self.Z_ref_) == 0:
            return [
                {
                    "available": False,
                    "method": SIMILARITY_METHOD_RU,
                    "threshold": threshold,
                    "reference_total": 0,
                    "similar_count": 0,
                    "similar_corrosion_rate": None,
                    "analogs": [],
                }
                for _ in range(len(X_cls))
            ]

        raw_q = self._extract_matrix(X_cls)
        Z_q = self._transform_matrix(raw_q)
        D = float(Z_q.shape[1])

        # Fast pairwise squared Euclidean distances via ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
        q_norm = np.sum(Z_q ** 2, axis=1, keepdims=True)
        r_norm = np.sum(self.Z_ref_ ** 2, axis=1, keepdims=True).T
        sq_dist = np.maximum(q_norm + r_norm - 2.0 * (Z_q @ self.Z_ref_.T), 0.0)
        sim_mat = 1.0 / (1.0 + np.sqrt(sq_dist / D))

        q_wells = wells.fillna("").astype(str).str.strip().to_numpy()
        results: list[dict[str, Any]] = []

        for i in range(len(X_cls)):
            sims = sim_mat[i].copy()
            # Exclude records belonging to the same well ID so analogs are genuine peer wells
            same_mask = self.wells_ == q_wells[i]
            sims[same_mask] = -1.0

            hit_mask = sims >= threshold
            sim_count = int(hit_mask.sum())
            sim_corr_rate: float | None = None
            if sim_count > 0:
                valid_y = self.fact_corr_[hit_mask]
                valid_y = valid_y[np.isfinite(valid_y)]
                if len(valid_y) > 0:
                    sim_corr_rate = round(float(np.mean(valid_y)), 4)

            # Pick top-k closest peer wells (even if below threshold, marked with above_threshold)
            order = np.argsort(-sims, kind="mergesort")
            chosen_idx: list[int] = []
            seen_wells: set[str] = set()
            for idx in order:
                if sims[idx] < 0.0:
                    break
                w_code = str(self.wells_[idx])
                if w_code in seen_wells:
                    continue
                seen_wells.add(w_code)
                chosen_idx.append(int(idx))
                if len(chosen_idx) >= top_k:
                    break

            analogs: list[dict[str, Any]] = []
            for j in chosen_idx:
                sim_val = float(sims[j])
                z_diff = np.abs(Z_q[i] - self.Z_ref_[j])
                # Only rank features where both target and analog had finite raw values
                valid_feat = np.isfinite(raw_q[i]) & np.isfinite(self.raw_ref_[j])
                valid_pos = np.where(valid_feat)[0]
                if len(valid_pos) >= 3:
                    sorted_pos = valid_pos[np.argsort(z_diff[valid_pos], kind="mergesort")]
                    match_pos = sorted_pos[:3]
                    diff_pos = sorted_pos[-3:][::-1]
                else:
                    match_pos = valid_pos
                    diff_pos = valid_pos

                matches: list[str] = []
                for f_idx in match_pos:
                    col = self.feature_cols[f_idx]
                    lbl, unit = _SHORT_LABELS.get(col, (col, ""))
                    u_str = f" {unit}" if unit else ""
                    matches.append(f"{lbl}: {_fmt_val(col, float(self.raw_ref_[j, f_idx]))}{u_str}")

                diffs: list[str] = []
                for f_idx in diff_pos:
                    if z_diff[f_idx] < 0.25:
                        continue
                    col = self.feature_cols[f_idx]
                    lbl, unit = _SHORT_LABELS.get(col, (col, ""))
                    u_str = f" {unit}" if unit else ""
                    v_q = _fmt_val(col, float(raw_q[i, f_idx]))
                    v_a = _fmt_val(col, float(self.raw_ref_[j, f_idx]))
                    diffs.append(f"{lbl}: {v_q} vs {v_a}{u_str}")

                fc = self.fact_corr_[j]
                rt = self.rates_[j]
                sp_key = str(self.splits_[j])
                analogs.append(
                    {
                        "well": str(self.wells_[j]),
                        "field": str(self.fields_[j]),
                        "split": sp_key,
                        "split_ru": _SPLIT_LABELS.get(sp_key, sp_key),
                        "similarity": round(sim_val, 4),
                        "similarity_pct": round(sim_val * 100.0, 1),
                        "above_threshold": bool(sim_val >= threshold),
                        "fact_corrosion": None if not np.isfinite(fc) else int(fc),
                        "rate_mm_yr": None if not np.isfinite(rt) else round(float(rt), 2),
                        "matching_features": matches,
                        "differing_features": diffs,
                    }
                )

            results.append(
                {
                    "available": True,
                    "method": SIMILARITY_METHOD_RU,
                    "threshold": threshold,
                    "reference_total": int(len(self.Z_ref_)),
                    "similar_count": sim_count,
                    "similar_corrosion_rate": sim_corr_rate,
                    "analogs": analogs,
                }
            )
        return results


similar_well_index = SimilarWellIndex()
