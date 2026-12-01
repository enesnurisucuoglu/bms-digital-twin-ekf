"""Physics-based 2-RC Thevenin equivalent circuit and lumped thermal model for a Li-Ion NMC cell.

Sign convention throughout this module:
- Positive current_a (> 0): Discharge (SoC decreases, V_term < OCV).
- Negative current_a (< 0): Charge (SoC increases, V_term > OCV).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Union

import numpy as np

# Analytical NMC 18650/21700 OCV curve coefficients:
# OCV(z) = C0 + C1*z + C2*z^2 + C3*z^3 - A_EXP * exp(-K_EXP * z)
OCV_C0: float = 3.40
OCV_C1: float = 0.72
OCV_C2: float = 0.14
OCV_C3: float = -0.06
OCV_A_EXP: float = 0.40
OCV_K_EXP: float = 18.0

# Arrhenius resistance temperature/aging model constants
ARRHENIUS_EA_OVER_R: float = 2400.0  # K
T_REF_K: float = 298.15  # 25.0 degC in Kelvin
AGING_R_COEFF: float = 2.5  # Resistance growth factor per unit SoH loss

ArrayOrFloat = Union[float, np.ndarray]


@dataclass
class CellParams:
    """Electro-thermal parameters for a nominal 3.5 Ah NMC 18650/21700 Li-Ion cell."""

    capacity_ah: float = 3.5
    r0_nom: float = 0.032  # Ohmic resistance at 25 degC [Ohm]
    r1: float = 0.018  # Fast RC branch resistance [Ohm]
    c1: float = 1800.0  # Fast RC branch capacitance [F] (tau1 ~ 32.4 s)
    r2: float = 0.025  # Slow RC branch resistance [Ohm]
    c2: float = 12000.0  # Slow RC branch capacitance [F] (tau2 ~ 300.0 s)
    c_th: float = 45.0  # Lumped thermal mass [J/K]
    r_th: float = 12.0  # Thermal resistance to ambient [K/W]
    t_amb_c: float = 25.0  # Ambient temperature [degC]
    v_min: float = 2.8  # Minimum operating voltage [V]
    v_max: float = 4.2  # Maximum operating voltage [V]
    i_max_charge: float = 3.5  # Max continuous charge current [A] (1C)
    i_max_discharge: float = 10.5  # Max continuous discharge current [A] (3C)
    t_max_c: float = 55.0  # Max operating temperature [degC]


def ocv_from_soc(soc: ArrayOrFloat) -> ArrayOrFloat:
    """Compute open-circuit voltage OCV(SoC) for an NMC Li-Ion cell.

    Uses a smooth, strictly monotonic analytical formula spanning ~3.00 V (SoC=0)
    to ~4.20 V (SoC=1) that is straightforward to replicate identically in C99 and JS:
        OCV(z) = 3.40 + 0.72*z + 0.14*z^2 - 0.06*z^3 - 0.40*exp(-18.0*z)

    Args:
        soc: State of charge in [0, 1] (scalar float or NumPy array).

    Returns:
        Open-circuit voltage in Volts (float if scalar input, ndarray otherwise).
    """
    is_scalar = np.isscalar(soc)
    z = np.clip(np.asarray(soc, dtype=np.float64), 0.0, 1.0)
    ocv = (
        OCV_C0
        + OCV_C1 * z
        + OCV_C2 * (z**2)
        + OCV_C3 * (z**3)
        - OCV_A_EXP * np.exp(-OCV_K_EXP * z)
    )
    if is_scalar:
        return float(ocv)
    return ocv


def docv_dsoc(soc: ArrayOrFloat) -> ArrayOrFloat:
    """Compute exact analytical derivative dOCV/dSoC (> 0 everywhere on [0, 1]).

        dOCV/dz = 0.72 + 0.28*z - 0.18*z^2 + 7.20*exp(-18.0*z)

    Args:
        soc: State of charge in [0, 1] (scalar float or NumPy array).

    Returns:
        Derivative dOCV/dSoC in Volts per unit SoC.
    """
    is_scalar = np.isscalar(soc)
    z = np.clip(np.asarray(soc, dtype=np.float64), 0.0, 1.0)
    deriv = (
        OCV_C1
        + 2.0 * OCV_C2 * z
        + 3.0 * OCV_C3 * (z**2)
        + (OCV_A_EXP * OCV_K_EXP) * np.exp(-OCV_K_EXP * z)
    )
    if is_scalar:
        return float(deriv)
    return deriv


def r0_at_temp(r0_nom: float, temp_c: float, soh: float = 1.0) -> float:
    """Compute temperature- and aging-dependent internal resistance R0.

    Applies an Arrhenius temperature scaling anchored at 25 degC and linear
    resistance growth as State of Health (SoH) degrades below 1.0.

    Args:
        r0_nom: Nominal ohmic resistance at 25 degC and SoH=1.0 [Ohm].
        temp_c: Cell temperature [degC].
        soh: State of Health in (0, 1] (default 1.0).

    Returns:
        Effective ohmic resistance R0 [Ohm].
    """
    temp_clamped = max(-40.0, min(120.0, float(temp_c)))
    soh_clamped = max(0.2, min(1.2, float(soh)))
    temp_k = temp_clamped + 273.15
    temp_factor = math.exp(ARRHENIUS_EA_OVER_R * (1.0 / temp_k - 1.0 / T_REF_K))
    aging_factor = 1.0 + AGING_R_COEFF * (1.0 - soh_clamped)
    return float(r0_nom * temp_factor * aging_factor)


class LiIonCell2RC:
    """Electro-thermal 2-RC Thevenin equivalent circuit Li-Ion cell model."""

    def __init__(
        self,
        params: CellParams | None = None,
        soc_init: float = 0.85,
        temp_init: float = 25.0,
        soh: float = 1.0,
    ) -> None:
        self.params: CellParams = params if params is not None else CellParams()
        self.soc: float = float(np.clip(soc_init, 0.0, 1.0))
        self.v_rc1: float = 0.0
        self.v_rc2: float = 0.0
        self.temp_c: float = float(temp_init)
        self.soh: float = float(np.clip(soh, 0.2, 1.2))
        self.q_eff_ah: float = float(self.params.capacity_ah * self.soh)

    def step(self, current_a: float, dt: float) -> dict[str, float]:
        """Advance cell electro-thermal state by dt seconds under constant current.

        Uses exact discrete-time exponential integration for both RC polarization
        branches and the lumped thermal ODE.

        Args:
            current_a: Load current [A]. Positive = discharge, negative = charge.
            dt: Time step duration [s] (must be > 0).

        Returns:
            Dictionary with keys:
                v_term, ocv, soc, v_rc1, v_rc2, temp_c, r0, p_loss_w.
        """
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        i_load = float(current_a)
        p = self.params

        # 1. Effective ohmic resistance at current temperature and SoH
        r0 = r0_at_temp(p.r0_nom, self.temp_c, self.soh)

        # 2. Coulomb counting update
        dsoc = -(i_load * dt) / (3600.0 * self.q_eff_ah)
        self.soc = float(np.clip(self.soc + dsoc, 0.0, 1.0))

        # 3. Exact discrete exponential RC polarization updates
        tau1 = p.r1 * p.c1
        tau2 = p.r2 * p.c2
        alpha1 = math.exp(-dt / tau1)
        alpha2 = math.exp(-dt / tau2)

        self.v_rc1 = alpha1 * self.v_rc1 + p.r1 * (1.0 - alpha1) * i_load
        self.v_rc2 = alpha2 * self.v_rc2 + p.r2 * (1.0 - alpha2) * i_load

        # 4. Irreversible heat generation (Joule + RC polarization dissipation)
        p_loss_w = (
            (i_load * i_load) * r0
            + (self.v_rc1 * self.v_rc1) / p.r1
            + (self.v_rc2 * self.v_rc2) / p.r2
        )

        # 5. Exact discrete exponential thermal update
        tau_th = p.r_th * p.c_th
        alpha_th = math.exp(-dt / tau_th)
        self.temp_c = (
            p.t_amb_c
            + (self.temp_c - p.t_amb_c) * alpha_th
            + p.r_th * p_loss_w * (1.0 - alpha_th)
        )

        # 6. Terminal voltage
        ocv = float(ocv_from_soc(self.soc))
        v_term = ocv - i_load * r0 - self.v_rc1 - self.v_rc2

        return {
            "v_term": float(v_term),
            "ocv": ocv,
            "soc": float(self.soc),
            "v_rc1": float(self.v_rc1),
            "v_rc2": float(self.v_rc2),
            "temp_c": float(self.temp_c),
            "r0": float(r0),
            "p_loss_w": float(p_loss_w),
        }


def generate_ev_drive_cycle(
    duration_s: float = 1800.0, dt: float = 1.0, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic EV drive-cycle current profile with accel, cruise, regen, and rest.

    Args:
        duration_s: Total profile duration [s].
        dt: Sampling interval [s].
        seed: Random seed for deterministic profile generation.

    Returns:
        Tuple (t, current_a) of 1D float64 NumPy arrays.
        Positive current_a = discharge (traction), negative = regenerative braking.
    """
    if duration_s <= 0.0 or dt <= 0.0:
        raise ValueError("duration_s and dt must be positive.")

    rng = np.random.default_rng(seed)
    n_steps = max(1, int(round(duration_s / dt)))
    t = np.arange(n_steps, dtype=np.float64) * dt
    raw_current = np.zeros(n_steps, dtype=np.float64)

    idx = 0
    # Guarantee at least one rest, acceleration, cruise, and regen segment
    segment_types = ["accel", "cruise", "regen", "rest"]
    seg_count = 0

    while idx < n_steps:
        if seg_count < len(segment_types):
            seg_type = segment_types[seg_count]
        else:
            seg_type = rng.choice(
                segment_types, p=[0.28, 0.34, 0.20, 0.18]
            )
        seg_count += 1

        if seg_type == "rest":
            seg_dur = float(rng.uniform(15.0, 45.0))
            level = 0.0
        elif seg_type == "cruise":
            seg_dur = float(rng.uniform(25.0, 70.0))
            level = float(rng.uniform(1.5, 3.8))
        elif seg_type == "accel":
            seg_dur = float(rng.uniform(10.0, 25.0))
            level = float(rng.uniform(5.0, 8.8))
        else:  # regen
            seg_dur = float(rng.uniform(8.0, 20.0))
            level = float(rng.uniform(-3.0, -1.2))

        seg_len = max(1, int(round(seg_dur / dt)))
        end_idx = min(n_steps, idx + seg_len)
        seg_n = end_idx - idx

        if seg_type == "rest":
            raw_current[idx:end_idx] = 0.0
        else:
            noise = rng.normal(0.0, 0.18, size=seg_n)
            raw_current[idx:end_idx] = level + noise

        idx = end_idx

    # Apply mild smoothing (3-second window) to mimic vehicle inverter slew rate
    win = max(1, int(round(3.0 / dt)))
    if win > 1 and n_steps >= win:
        kernel = np.ones(win, dtype=np.float64) / win
        current_a = np.convolve(raw_current, kernel, mode="same")
    else:
        current_a = raw_current

    # Keep within safe nominal cell limits [-3.5 A, +10.0 A]
    current_a = np.clip(current_a, -3.5, 10.0)
    return t, current_a


def generate_thermal_stress_profile(
    duration_s: float = 900.0, dt: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a high-C discharge pulsing profile (up to 3C) to trigger thermal derating/OTP.

    Args:
        duration_s: Total profile duration [s].
        dt: Sampling interval [s].

    Returns:
        Tuple (t, current_a) of 1D float64 NumPy arrays.
    """
    if duration_s <= 0.0 or dt <= 0.0:
        raise ValueError("duration_s and dt must be positive.")

    n_steps = max(1, int(round(duration_s / dt)))
    t = np.arange(n_steps, dtype=np.float64) * dt
    current_a = np.zeros(n_steps, dtype=np.float64)

    # Repeating 60s cycle: 50s at 3C (10.5 A) high-load discharge + 10s at 1C (3.5 A)
    cycle_pos = np.mod(t, 60.0)
    current_a[cycle_pos < 50.0] = 10.5
    current_a[cycle_pos >= 50.0] = 3.5

    return t, current_a
