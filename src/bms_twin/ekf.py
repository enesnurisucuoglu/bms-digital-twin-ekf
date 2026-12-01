"""Extended Kalman Filter (EKF) for Li-ion battery SoC estimation and RLS SoH tracking.

Implements a 3-state Thevenin 2-RC Extended Kalman Filter with Joseph-form
covariance updates for guaranteed numerical symmetry and positive definiteness,
a naive Coulomb Counting baseline, a Recursive Least Squares (RLS) online
internal-resistance / SoH estimator, and standard error metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

try:
    from bms_twin.cell_model import (
        docv_dsoc as _cell_docv_dsoc,
        ocv_from_soc as _cell_ocv_from_soc,
        r0_at_temp as _cell_r0_at_temp,
    )
except ImportError:
    _cell_ocv_from_soc = None
    _cell_docv_dsoc = None
    _cell_r0_at_temp = None


# ---------------------------------------------------------------------------
# Default NMC OCV curve and Arrhenius R0(T) helpers (used when cell_model is
# not yet imported or when callers do not pass custom callables).
# ---------------------------------------------------------------------------

def default_ocv(soc: float) -> float:
    """Smooth, strictly monotonic NMC Li-ion OCV(SoC) curve in [3.00, 4.20] V."""
    z = float(np.clip(soc, 0.0, 1.0))
    return (
        3.40
        + 0.72 * z
        + 0.14 * (z ** 2)
        - 0.06 * (z ** 3)
        - 0.40 * float(np.exp(-18.0 * z))
    )


def default_docv(soc: float) -> float:
    """Analytical derivative dOCV/dSoC (V per unit SoC) of ``default_ocv``."""
    z = float(np.clip(soc, 0.0, 1.0))
    return (
        0.72
        + 0.28 * z
        - 0.18 * (z ** 2)
        + 7.20 * float(np.exp(-18.0 * z))
    )


def default_r0_at_temp(
    r0_nom: float,
    temp_c: float,
    soh: float = 1.0,
    beta: float = 2400.0,
    aging_r_coeff: float = 2.5,
) -> float:
    """Arrhenius temperature and aging scaling of internal ohmic resistance R0 (ref 25 C)."""
    t_clamped = max(-40.0, min(120.0, float(temp_c)))
    soh_clamped = max(0.2, min(1.2, float(soh)))
    t_k = t_clamped + 273.15
    t_ref_k = 298.15
    temp_factor = float(np.exp(beta * ((1.0 / t_k) - (1.0 / t_ref_k))))
    aging_factor = 1.0 + aging_r_coeff * (1.0 - soh_clamped)
    return float(r0_nom) * temp_factor * aging_factor


def _resolve_ocv_fn(ocv_fn: Optional[Callable[[float], float]]) -> Callable[[float], float]:
    if ocv_fn is not None:
        return ocv_fn
    if _cell_ocv_from_soc is not None:
        return _cell_ocv_from_soc
    return default_ocv


def _resolve_docv_fn(docv_fn: Optional[Callable[[float], float]]) -> Callable[[float], float]:
    if docv_fn is not None:
        return docv_fn
    if _cell_docv_dsoc is not None:
        return _cell_docv_dsoc
    return default_docv


def _resolve_r0_fn(
    r0_temp_fn: Optional[Callable[[float, float], float]] = None,
) -> Callable[[float, float], float]:
    if r0_temp_fn is not None:
        return r0_temp_fn
    if _cell_r0_at_temp is not None:
        return _cell_r0_at_temp
    return default_r0_at_temp


# ---------------------------------------------------------------------------
# EKF Parameters & 3-State Extended Kalman Filter
# ---------------------------------------------------------------------------

@dataclass
class EKFParams:
    """Parameters for the 2-RC Thevenin battery Extended Kalman Filter.

    Defaults match ``CellParams`` for a 3.5 Ah NMC cylindrical cell.
    """

    capacity_ah: float = 3.5
    r0_nom: float = 0.032
    r1: float = 0.018
    c1: float = 1800.0
    r2: float = 0.025
    c2: float = 12000.0
    q_soc: float = 1e-7
    q_rc1: float = 1e-6
    q_rc2: float = 1e-6
    r_meas: float = 4e-4


class BatteryEKF:
    """3-state Extended Kalman Filter for Li-ion battery SoC estimation.

    State vector:
        ``x = [soc, v_rc1, v_rc2]^T``

    Sign convention:
        Positive ``current_a`` denotes **discharging** (SoC decreases, terminal
        voltage sags below OCV). Negative ``current_a`` denotes **charging**.
    """

    def __init__(
        self,
        params: Optional[EKFParams] = None,
        soc_init: float = 0.5,
        soh: float = 1.0,
        ocv_fn: Optional[Callable[[float], float]] = None,
        docv_fn: Optional[Callable[[float], float]] = None,
        r0_temp_fn: Optional[Callable[[float, float], float]] = None,
        p_init: Optional[np.ndarray] = None,
    ) -> None:
        self.params = params if params is not None else EKFParams()
        self.soh = float(np.clip(soh, 0.1, 1.5))
        self.ocv_fn = _resolve_ocv_fn(ocv_fn)
        self.docv_fn = _resolve_docv_fn(docv_fn)
        self.r0_temp_fn = _resolve_r0_fn(r0_temp_fn)

        self.x = np.array([float(np.clip(soc_init, 0.0, 1.0)), 0.0, 0.0], dtype=np.float64)
        if p_init is not None:
            self.P = np.array(p_init, dtype=np.float64).copy()
        else:
            # Initial uncertainty: ~22% 1-sigma on SoC, 10 mV on RC polarization branches
            self.P = np.diag([0.05, 1e-4, 1e-4]).astype(np.float64)

        self.Q = np.diag(
            [self.params.q_soc, self.params.q_rc1, self.params.q_rc2]
        ).astype(np.float64)

    def reset(self, soc_init: float = 0.5, soh: Optional[float] = None) -> None:
        """Reset filter state and covariance."""
        if soh is not None:
            self.soh = float(np.clip(soh, 0.1, 1.5))
        self.x = np.array([float(np.clip(soc_init, 0.0, 1.0)), 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.05, 1e-4, 1e-4]).astype(np.float64)

    def step(
        self,
        current_a: float,
        v_meas: float,
        dt: float,
        temp_c: float = 25.0,
    ) -> dict[str, float]:
        """Advance the EKF by one time step ``dt`` (seconds).

        Parameters
        ----------
        current_a:
            Measured pack/cell current in Amperes (positive = discharge).
        v_meas:
            Measured terminal voltage in Volts.
        dt:
            Time step in seconds (must be > 0).
        temp_c:
            Cell temperature in degrees Celsius (default 25.0).

        Returns
        -------
        dict with keys:
            ``soc_est``, ``v_rc1_est``, ``v_rc2_est``, ``v_pred``,
            ``innovation``, ``soc_std``.
        """
        p = self.params
        i_a = float(current_a)
        v_m = float(v_meas)
        dt_s = float(dt)
        t_c = float(temp_c)

        q_eff_coulombs = 3600.0 * p.capacity_ah * self.soh
        tau1 = p.r1 * p.c1
        tau2 = p.r2 * p.c2
        alpha1 = float(np.exp(-dt_s / tau1))
        alpha2 = float(np.exp(-dt_s / tau2))

        # 1. State prediction
        soc_pred = float(np.clip(self.x[0] - (i_a * dt_s) / q_eff_coulombs, 0.0, 1.0))
        v_rc1_pred = alpha1 * self.x[1] + p.r1 * (1.0 - alpha1) * i_a
        v_rc2_pred = alpha2 * self.x[2] + p.r2 * (1.0 - alpha2) * i_a
        x_pred = np.array([soc_pred, v_rc1_pred, v_rc2_pred], dtype=np.float64)

        # 2. Covariance prediction: P_{k|k-1} = F P F^T + Q
        F = np.diag([1.0, alpha1, alpha2])
        P_pred = F @ self.P @ F.T + self.Q

        # 3. Measurement prediction & Jacobian
        r0 = float(self.r0_temp_fn(p.r0_nom, t_c))
        ocv_pred = float(self.ocv_fn(soc_pred))
        docv = float(self.docv_fn(soc_pred))

        v_pred = ocv_pred - i_a * r0 - v_rc1_pred - v_rc2_pred
        innovation = v_m - v_pred

        H = np.array([docv, -1.0, -1.0], dtype=np.float64)

        # 4. Innovation covariance & Kalman gain
        PHt = P_pred @ H
        S = float(H @ PHt) + p.r_meas
        if S < 1e-12:
            S = 1e-12
        K = PHt / S  # shape (3,)

        # 5. State update
        x_upd = x_pred + K * innovation
        x_upd[0] = float(np.clip(x_upd[0], 0.0, 1.0))

        # 6. Joseph-form covariance update for guaranteed symmetry & PSD:
        #    P = (I - K H) P_pred (I - K H)^T + R * K K^T
        I_KH = np.eye(3, dtype=np.float64) - np.outer(K, H)
        P_upd = I_KH @ P_pred @ I_KH.T + p.r_meas * np.outer(K, K)
        P_upd = 0.5 * (P_upd + P_upd.T)

        self.x = x_upd
        self.P = P_upd

        soc_var = float(P_upd[0, 0])
        soc_std = float(np.sqrt(soc_var)) if soc_var > 0.0 else 0.0

        return {
            "soc_est": float(x_upd[0]),
            "v_rc1_est": float(x_upd[1]),
            "v_rc2_est": float(x_upd[2]),
            "v_pred": float(v_pred),
            "innovation": float(innovation),
            "soc_std": soc_std,
        }

    def run_trace(
        self,
        currents: np.ndarray,
        v_meas_arr: np.ndarray,
        dt: float,
        temps: Optional[np.ndarray] = None,
    ) -> dict[str, np.ndarray]:
        """Run the EKF over an entire time-series trace.

        Parameters
        ----------
        currents:
            1D array of measured currents (A).
        v_meas_arr:
            1D array of measured terminal voltages (V).
        dt:
            Constant time step (s).
        temps:
            Optional 1D array of cell temperatures (deg C). Defaults to 25.0 C.

        Returns
        -------
        dict of numpy arrays: ``soc_est``, ``v_pred``, ``innovation``, ``soc_std``.
        """
        i_arr = np.asarray(currents, dtype=np.float64)
        v_arr = np.asarray(v_meas_arr, dtype=np.float64)
        n = len(i_arr)
        if len(v_arr) != n:
            raise ValueError(f"currents ({n}) and v_meas_arr ({len(v_arr)}) must have equal length.")

        if temps is None:
            t_arr = np.full(n, 25.0, dtype=np.float64)
        else:
            t_arr = np.asarray(temps, dtype=np.float64)
            if len(t_arr) != n:
                raise ValueError(f"temps ({len(t_arr)}) must match currents length ({n}).")

        soc_est = np.empty(n, dtype=np.float64)
        v_pred = np.empty(n, dtype=np.float64)
        innovation = np.empty(n, dtype=np.float64)
        soc_std = np.empty(n, dtype=np.float64)

        for k in range(n):
            res = self.step(float(i_arr[k]), float(v_arr[k]), dt, float(t_arr[k]))
            soc_est[k] = res["soc_est"]
            v_pred[k] = res["v_pred"]
            innovation[k] = res["innovation"]
            soc_std[k] = res["soc_std"]

        return {
            "soc_est": soc_est,
            "v_pred": v_pred,
            "innovation": innovation,
            "soc_std": soc_std,
        }


# ---------------------------------------------------------------------------
# Naive Coulomb Counting Baseline
# ---------------------------------------------------------------------------

def coulomb_counting_trace(
    currents: np.ndarray,
    dt: float,
    capacity_ah: float,
    soc_init: float,
) -> np.ndarray:
    """Open-loop Coulomb Counting integrator baseline (positive current = discharge)."""
    i_arr = np.asarray(currents, dtype=np.float64)
    n = len(i_arr)
    soc_trace = np.empty(n, dtype=np.float64)
    q_coulombs = 3600.0 * float(capacity_ah)
    soc = float(np.clip(soc_init, 0.0, 1.0))

    for k in range(n):
        soc = float(np.clip(soc - (float(i_arr[k]) * float(dt)) / q_coulombs, 0.0, 1.0))
        soc_trace[k] = soc

    return soc_trace


# ---------------------------------------------------------------------------
# Online RLS Internal Resistance & SoH Estimator
# ---------------------------------------------------------------------------

class RLSSoHEstimator:
    """Recursive Least Squares (RLS) online estimator of ohmic resistance R0 and SoH.

    Tracks instantaneous voltage/current steps ``delta_v ≈ -R0 * delta_i`` using
    exponentially weighted RLS with forgetting factor ``lam``.
    """

    def __init__(
        self,
        r0_nom: float = 0.032,
        capacity_nom_ah: float = 3.5,
        lam: float = 0.995,
        min_delta_i: float = 0.05,
        p_init: float = 10.0,
        aging_r_coeff: float = 2.5,
    ) -> None:
        self.r0_nom = float(r0_nom)
        self.capacity_nom_ah = float(capacity_nom_ah)
        self.lam = float(lam)
        self.min_delta_i = float(min_delta_i)
        self.aging_r_coeff = float(aging_r_coeff)
        self.r0_est = float(r0_nom)
        self.p = float(p_init)
        self.update_count = 0

    def update(self, delta_i: float, delta_v: float) -> float:
        """Ingest one current/voltage transition ``(delta_i, delta_v)`` and return updated R0 (Ohm).

        Uses standard battery sign convention: ``delta_i = I[k] - I[k-1]`` and
        ``delta_v = V[k] - V[k-1]`` so that ``-delta_v ≈ R0 * delta_i``.
        """
        di = float(delta_i)
        dv = float(delta_v)

        if abs(di) < self.min_delta_i:
            return self.r0_est

        y = -dv
        denom = self.lam + (di * di) * self.p
        gain = (self.p * di) / denom
        err = y - self.r0_est * di

        self.r0_est = float(
            np.clip(self.r0_est + gain * err, 0.2 * self.r0_nom, 5.0 * self.r0_nom)
        )
        self.p = ((1.0 - gain * di) * self.p) / self.lam
        self.update_count += 1
        return self.r0_est

    def estimate_soh_from_r0(self, r0_est: Optional[float] = None) -> float:
        """Map estimated ohmic resistance R0 to a State-of-Health index in [0.0, 1.0].

        Inverts the linear resistance-growth aging law
        ``R0 = R0_nom * (1 + aging_r_coeff * (1 - SoH))`` (default ``aging_r_coeff = 2.5``,
        matching ``cell_model.AGING_R_COEFF`` so 50% resistance growth corresponds to SoH = 0.80).
        """
        r0 = self.r0_est if r0_est is None else float(r0_est)
        soh = 1.0 - ((r0 / self.r0_nom) - 1.0) / self.aging_r_coeff
        return float(np.clip(soh, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Error Metrics
# ---------------------------------------------------------------------------

def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Square Error."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(a - b)))


def compute_max_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Maximum Absolute Error."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    return float(np.max(np.abs(a - b)))
