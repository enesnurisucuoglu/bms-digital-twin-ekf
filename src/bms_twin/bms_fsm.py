"""4S1P Battery Pack Simulator, Passive Balancing, Thermal Derating & BMS Protection FSM."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

import numpy as np

from .cell_model import CellParams, LiIonCell2RC, ocv_from_soc, r0_at_temp


class BMSState(Enum):
    """Finite State Machine states for the Battery Management System."""

    IDLE = "IDLE"
    CHARGE_CC = "CHARGE_CC"
    CHARGE_CV = "CHARGE_CV"
    DISCHARGE = "DISCHARGE"
    BALANCING = "BALANCING"
    FAULT_OVP = "FAULT_OVP"
    FAULT_UVP = "FAULT_UVP"
    FAULT_OCP = "FAULT_OCP"
    FAULT_OTP = "FAULT_OTP"


_FAULT_STATES = frozenset(
    {
        BMSState.FAULT_OVP,
        BMSState.FAULT_UVP,
        BMSState.FAULT_OCP,
        BMSState.FAULT_OTP,
    }
)


@dataclass
class BMSLimits:
    """Safety protection thresholds, thermal derating, and passive balancing parameters."""

    v_ovp: float = 4.22  # Over-voltage protection threshold [V]
    v_uvp: float = 2.75  # Under-voltage protection threshold [V]
    i_ocp_dis: float = 11.0  # Discharge over-current protection [A]
    i_ocp_chg: float = 4.0  # Charge over-current protection [A] (magnitude)
    t_otp_c: float = 55.0  # Over-temperature protection shutdown [degC]
    t_derate_c: float = 45.0  # Thermal derating onset temperature [degC]
    balance_thresh_v: float = 0.015  # Passive balancing activation spread [V]
    r_bleed_ohm: float = 33.0  # Passive bleed resistor [Ohm]


class Pack4S1PSimulator:
    """4-series, 1-parallel (4S1P) Li-Ion pack simulator with BMS FSM & passive balancing."""

    def __init__(
        self,
        initial_socs: Sequence[float] = (0.82, 0.78, 0.85, 0.76),
        soh_cells: Sequence[float] = (1.0, 0.98, 1.0, 0.96),
        params: CellParams | None = None,
        limits: BMSLimits | None = None,
    ) -> None:
        if len(initial_socs) != 4 or len(soh_cells) != 4:
            raise ValueError("Pack4S1PSimulator requires exactly 4 cells for initial_socs and soh_cells.")

        self.params: CellParams = params if params is not None else CellParams()
        self.limits: BMSLimits = limits if limits is not None else BMSLimits()
        self.cells: list[LiIonCell2RC] = [
            LiIonCell2RC(
                params=self.params,
                soc_init=float(soc),
                temp_init=self.params.t_amb_c,
                soh=float(soh),
            )
            for soc, soh in zip(initial_socs, soh_cells)
        ]
        self.state: BMSState = BMSState.IDLE
        self._last_cell_v: list[float] = [float(ocv_from_soc(c.soc)) for c in self.cells]

    def reset_faults(self) -> None:
        """Clear a latched fault state and return the BMS FSM to IDLE."""
        if self.state in _FAULT_STATES:
            self.state = BMSState.IDLE

    def _compute_derating(self) -> tuple[float, bool]:
        """Compute thermal derating factor in [0, 1] and OTP trip status."""
        t_max = max(c.temp_c for c in self.cells)
        if t_max >= self.limits.t_otp_c:
            return 0.0, True
        if t_max > self.limits.t_derate_c:
            span = max(1e-6, self.limits.t_otp_c - self.limits.t_derate_c)
            factor = max(0.0, min(1.0, (self.limits.t_otp_c - t_max) / span))
            return factor, False
        return 1.0, False

    def _compute_cv_current(self, dt: float) -> float:
        """Compute exact CV charge current (<= 0 A) holding max cell voltage at params.v_max."""
        p = self.params
        alpha1 = math.exp(-dt / (p.r1 * p.c1))
        alpha2 = math.exp(-dt / (p.r2 * p.c2))

        i_cv_candidates: list[float] = []
        for cell in self.cells:
            r0 = r0_at_temp(p.r0_nom, cell.temp_c, cell.soh)
            v_no_load = float(ocv_from_soc(cell.soc)) - alpha1 * cell.v_rc1 - alpha2 * cell.v_rc2
            r_step = r0 + p.r1 * (1.0 - alpha1) + p.r2 * (1.0 - alpha2)
            # Negative current raises terminal voltage: v_term = v_no_load - I * r_step <= v_max
            headroom = p.v_max - v_no_load
            i_req = -max(0.0, headroom / max(r_step, 1e-6))
            i_cv_candidates.append(i_req)

        # Least negative (smallest magnitude) charge current respects all 4 cells
        return max(i_cv_candidates)

    def _compute_bleed_mask(self, cell_v: Sequence[float], enable_balancing: bool) -> list[bool]:
        """Determine which cells activate their passive bleed resistors."""
        if not enable_balancing:
            return [False, False, False, False]
        v_min = min(cell_v)
        return [(v - v_min) > self.limits.balance_thresh_v for v in cell_v]

    def step(self, cmd_current_a: float, dt: float, mode: str = "auto") -> dict:
        """Advance the 4S1P pack and BMS FSM by one time step.

        Args:
            cmd_current_a: Requested pack current [A]. Positive = discharge, negative = charge.
            dt: Time step duration [s] (> 0).
            mode: Operating mode ("auto", "cc_cv", "balance", or "discharge").

        Returns:
            Dictionary with keys:
                state, pack_v, cell_v, cell_soc, cell_temp,
                actual_current_a, bleed_mask, v_spread, derating_factor.
        """
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        cmd = float(cmd_current_a)
        derating_factor, otp_tripped = self._compute_derating()
        actual_current_a = 0.0
        bleed_mask = [False, False, False, False]

        # 1. Check latched fault or immediate pre-step protections
        if self.state in _FAULT_STATES:
            actual_current_a = 0.0
        elif otp_tripped:
            self.state = BMSState.FAULT_OTP
            actual_current_a = 0.0
        elif cmd > self.limits.i_ocp_dis or cmd < -self.limits.i_ocp_chg:
            self.state = BMSState.FAULT_OCP
            actual_current_a = 0.0
        else:
            # Determine operating current & nominal FSM state based on mode
            if mode == "balance":
                actual_current_a = 0.0
                bleed_mask = self._compute_bleed_mask(self._last_cell_v, enable_balancing=True)
                self.state = BMSState.BALANCING if any(bleed_mask) else BMSState.IDLE

            elif mode == "cc_cv":
                req_cc_mag = abs(cmd) if abs(cmd) > 1e-9 else self.params.i_max_charge
                i_cc = -min(req_cc_mag, self.params.i_max_charge) * derating_factor
                i_cv = self._compute_cv_current(dt) * derating_factor
                c_over_20 = 0.05 * self.params.capacity_ah

                if i_cv > i_cc:
                    # Voltage-limited CV phase (|i_cv| < |i_cc|)
                    if abs(i_cv) <= c_over_20:
                        actual_current_a = 0.0
                        bleed_mask = self._compute_bleed_mask(self._last_cell_v, enable_balancing=True)
                        self.state = BMSState.BALANCING if any(bleed_mask) else BMSState.IDLE
                    else:
                        actual_current_a = i_cv
                        self.state = BMSState.CHARGE_CV
                        bleed_mask = self._compute_bleed_mask(self._last_cell_v, enable_balancing=True)
                else:
                    actual_current_a = i_cc
                    self.state = BMSState.CHARGE_CC
                    bleed_mask = self._compute_bleed_mask(self._last_cell_v, enable_balancing=True)

            else:  # "auto" or "discharge"
                # Apply thermal derating and cell continuous current limits
                if cmd > 1e-9:
                    actual_current_a = min(cmd, self.params.i_max_discharge) * derating_factor
                    self.state = BMSState.DISCHARGE
                elif cmd < -1e-9:
                    actual_current_a = max(cmd, -self.params.i_max_charge) * derating_factor
                    self.state = BMSState.CHARGE_CC
                    bleed_mask = self._compute_bleed_mask(self._last_cell_v, enable_balancing=True)
                else:
                    actual_current_a = 0.0
                    bleed_mask = self._compute_bleed_mask(self._last_cell_v, enable_balancing=True)
                    self.state = BMSState.BALANCING if any(bleed_mask) else BMSState.IDLE

            # Pre-step voltage guard: block further charge at OVP or discharge at UVP
            if actual_current_a < 0.0 and max(self._last_cell_v) >= self.limits.v_ovp:
                self.state = BMSState.FAULT_OVP
                actual_current_a = 0.0
                bleed_mask = [False, False, False, False]
            elif actual_current_a > 0.0 and min(self._last_cell_v) <= self.limits.v_uvp:
                self.state = BMSState.FAULT_UVP
                actual_current_a = 0.0
                bleed_mask = [False, False, False, False]

        # 2. Step each of the 4 series cells (adding passive bleed current where active)
        cell_v: list[float] = []
        cell_soc: list[float] = []
        cell_temp: list[float] = []

        for idx, cell in enumerate(self.cells):
            i_bleed = (
                self._last_cell_v[idx] / self.limits.r_bleed_ohm
                if bleed_mask[idx]
                else 0.0
            )
            res = cell.step(actual_current_a + i_bleed, dt)
            cell_v.append(res["v_term"])
            cell_soc.append(res["soc"])
            cell_temp.append(res["temp_c"])

        self._last_cell_v = cell_v

        # 3. Post-step safety limit monitoring (OVP / UVP / OTP)
        if self.state not in _FAULT_STATES:
            if max(cell_temp) >= self.limits.t_otp_c:
                self.state = BMSState.FAULT_OTP
            elif max(cell_v) >= self.limits.v_ovp:
                self.state = BMSState.FAULT_OVP
            elif min(cell_v) <= self.limits.v_uvp:
                self.state = BMSState.FAULT_UVP

        pack_v = float(sum(cell_v))
        v_spread = float(max(cell_v) - min(cell_v))

        return {
            "state": self.state,
            "pack_v": pack_v,
            "cell_v": cell_v,
            "cell_soc": cell_soc,
            "cell_temp": cell_temp,
            "actual_current_a": float(actual_current_a),
            "bleed_mask": bleed_mask,
            "v_spread": v_spread,
            "derating_factor": float(derating_factor),
        }

    def run_cc_cv_charge(self, dt: float = 1.0, max_steps: int = 7200) -> dict:
        """Run a full CC-CV charging sequence until cutoff, fault, or max_steps.

        Args:
            dt: Time step duration [s].
            max_steps: Maximum simulation steps.

        Returns:
            Dictionary of time-series arrays/lists for the charging trajectory.
        """
        t_list: list[float] = []
        states: list[str] = []
        pack_v: list[float] = []
        cell_v: list[list[float]] = []
        cell_soc: list[list[float]] = []
        cell_temp: list[list[float]] = []
        actual_i: list[float] = []
        bleed_mask: list[list[bool]] = []
        v_spread: list[float] = []
        derating: list[float] = []

        saw_cv = False
        for step_idx in range(max_steps):
            out = self.step(-self.params.i_max_charge, dt, mode="cc_cv")
            t_list.append(step_idx * dt)
            states.append(out["state"].value)
            pack_v.append(out["pack_v"])
            cell_v.append(out["cell_v"])
            cell_soc.append(out["cell_soc"])
            cell_temp.append(out["cell_temp"])
            actual_i.append(out["actual_current_a"])
            bleed_mask.append(out["bleed_mask"])
            v_spread.append(out["v_spread"])
            derating.append(out["derating_factor"])

            if out["state"] == BMSState.CHARGE_CV:
                saw_cv = True
            if out["state"] in _FAULT_STATES:
                break
            if saw_cv and out["state"] in (BMSState.IDLE, BMSState.BALANCING):
                break

        return {
            "t": np.asarray(t_list, dtype=np.float64),
            "state": states,
            "pack_v": np.asarray(pack_v, dtype=np.float64),
            "cell_v": np.asarray(cell_v, dtype=np.float64),
            "cell_soc": np.asarray(cell_soc, dtype=np.float64),
            "cell_temp": np.asarray(cell_temp, dtype=np.float64),
            "actual_current_a": np.asarray(actual_i, dtype=np.float64),
            "bleed_mask": np.asarray(bleed_mask, dtype=bool),
            "v_spread": np.asarray(v_spread, dtype=np.float64),
            "derating_factor": np.asarray(derating, dtype=np.float64),
        }

    def run_balancing_demo(self, duration_s: float = 3600.0, dt: float = 1.0) -> dict:
        """Run a passive bleed-resistor balancing demonstration at zero pack current.

        Args:
            duration_s: Total balancing duration [s].
            dt: Time step duration [s].

        Returns:
            Dictionary of time-series arrays/lists for the balancing trajectory.
        """
        n_steps = max(1, int(round(duration_s / dt)))
        t_list: list[float] = []
        states: list[str] = []
        pack_v: list[float] = []
        cell_v: list[list[float]] = []
        cell_soc: list[list[float]] = []
        cell_temp: list[list[float]] = []
        actual_i: list[float] = []
        bleed_mask: list[list[bool]] = []
        v_spread: list[float] = []
        derating: list[float] = []

        for step_idx in range(n_steps):
            out = self.step(0.0, dt, mode="balance")
            t_list.append(step_idx * dt)
            states.append(out["state"].value)
            pack_v.append(out["pack_v"])
            cell_v.append(out["cell_v"])
            cell_soc.append(out["cell_soc"])
            cell_temp.append(out["cell_temp"])
            actual_i.append(out["actual_current_a"])
            bleed_mask.append(out["bleed_mask"])
            v_spread.append(out["v_spread"])
            derating.append(out["derating_factor"])

        return {
            "t": np.asarray(t_list, dtype=np.float64),
            "state": states,
            "pack_v": np.asarray(pack_v, dtype=np.float64),
            "cell_v": np.asarray(cell_v, dtype=np.float64),
            "cell_soc": np.asarray(cell_soc, dtype=np.float64),
            "cell_temp": np.asarray(cell_temp, dtype=np.float64),
            "actual_current_a": np.asarray(actual_i, dtype=np.float64),
            "bleed_mask": np.asarray(bleed_mask, dtype=bool),
            "v_spread": np.asarray(v_spread, dtype=np.float64),
            "derating_factor": np.asarray(derating, dtype=np.float64),
        }
