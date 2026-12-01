#!/usr/bin/env python3
"""Export Python-verified BMS Digital Twin & EKF data bundle and plots for the static Web Studio.

Reads:
  - bms_twin.cell_model, bms_twin.bms_fsm, bms_twin.ekf
  - docs/benchmark_results.json
  - c_export/bms_ekf_core.h
  - docs/assets/01_*.png .. 05_*.png

Writes:
  - web/data/bms_bundle.json
  - web/assets/01_*.png .. 05_*.png
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bms_twin.bms_fsm import BMSLimits, Pack4S1PSimulator  # noqa: E402
from bms_twin.cell_model import (  # noqa: E402
    ARRHENIUS_EA_OVER_R,
    AGING_R_COEFF,
    CellParams,
    LiIonCell2RC,
    docv_dsoc,
    generate_ev_drive_cycle,
    generate_thermal_stress_profile,
    ocv_from_soc,
)
from bms_twin.ekf import BatteryEKF, EKFParams, coulomb_counting_trace  # noqa: E402


FIGURE_CATALOG: list[dict[str, str]] = [
    {
        "file": "01_ocv_and_ecm_response.png",
        "title": "01 · OCV–SoC Curve & 2-RC ECM Dynamic Response",
        "caption": "Nonlinear NMC OCV(SoC) lookup curve, dOCV/dSoC sensitivity, and 2-RC polarization voltage dynamics.",
    },
    {
        "file": "02_ekf_vs_coulomb_counting.png",
        "title": "02 · EKF State Estimation vs. Drifting Coulomb Counting",
        "caption": "Closed-loop 3-state EKF convergence from +20% initial SoC error under +150 mA current sensor bias.",
    },
    {
        "file": "03_thermal_and_derating.png",
        "title": "03 · High-C Thermal Stress, Active Derating & OTP Guard",
        "caption": "Lumped RC thermal model showing active current derating above 45°C and over-temperature protection at 55°C.",
    },
    {
        "file": "04_4s_pack_balancing_and_fsm.png",
        "title": "04 · 4S1P Pack Passive Balancing & BMS FSM Transitions",
        "caption": "Series-pack ΔV spread reduction via 33 Ω passive bleed resistors alongside BMS protection FSM states.",
    },
    {
        "file": "05_soh_degradation_and_residuals.png",
        "title": "05 · Online RLS SoH / R0 Tracking & EKF Innovation Residuals",
        "caption": "Recursive Least Squares internal resistance tracking under cell aging and zero-mean EKF voltage innovations.",
    },
]


def _round_list(arr: np.ndarray | list[float], ndigits: int = 4) -> list[float]:
    return [round(float(x), ndigits) for x in arr]


def _decimate_indices(n: int, max_points: int = 300) -> np.ndarray:
    if n <= max_points:
        return np.arange(n, dtype=int)
    return np.unique(np.linspace(0, n - 1, max_points, dtype=int))


def _simulate_ev_drive_cycle(params: CellParams, ekf_params: EKFParams) -> dict[str, Any]:
    dt = 1.0
    t, i_true = generate_ev_drive_cycle(duration_s=1800.0, dt=dt, seed=42)
    n = len(t)
    rng = np.random.default_rng(101)

    cell = LiIonCell2RC(params=params, soc_init=0.85, temp_init=25.0, soh=1.0)
    soc_true = np.empty(n)
    v_true = np.empty(n)
    temp_c = np.empty(n)
    for k in range(n):
        out = cell.step(float(i_true[k]), dt)
        soc_true[k] = out["soc"]
        v_true[k] = out["v_term"]
        temp_c[k] = out["temp_c"]

    i_meas = i_true + 0.150 + rng.normal(0.0, 0.015, size=n)
    v_meas = v_true + rng.normal(0.0, 0.005, size=n)

    ekf = BatteryEKF(params=ekf_params, soc_init=0.65, soh=1.0)
    ekf_res = ekf.run_trace(i_meas, v_meas, dt=dt, temps=temp_c)
    cc_soc = coulomb_counting_trace(i_meas, dt=dt, capacity_ah=params.capacity_ah, soc_init=0.65)

    idx = _decimate_indices(n, 300)
    return {
        "t": _round_list(t[idx], 1),
        "current_a": _round_list(i_true[idx], 3),
        "v_term": _round_list(v_true[idx], 4),
        "temp_c": _round_list(temp_c[idx], 2),
        "soc_true_pct": _round_list(soc_true[idx] * 100.0, 2),
        "soc_ekf_pct": _round_list(ekf_res["soc_est"][idx] * 100.0, 2),
        "soc_std_pct": _round_list(ekf_res["soc_std"][idx] * 100.0, 3),
        "soc_cc_pct": _round_list(cc_soc[idx] * 100.0, 2),
    }


def _simulate_cc_cv_charge(params: CellParams, limits: BMSLimits, ekf_params: EKFParams) -> dict[str, Any]:
    dt = 2.0
    n = 1200  # 2400 s
    pack = Pack4S1PSimulator(
        initial_socs=(0.20, 0.19, 0.21, 0.18),
        soh_cells=(1.0, 0.99, 1.0, 0.98),
        params=params,
        limits=limits,
    )
    ekf = BatteryEKF(params=ekf_params, soc_init=0.40, soh=1.0)
    rng = np.random.default_rng(202)

    t = np.arange(n, dtype=float) * dt
    i_act = np.empty(n)
    v_cell0 = np.empty(n)
    temp0 = np.empty(n)
    soc_true = np.empty(n)
    soc_ekf = np.empty(n)
    soc_std = np.empty(n)
    states: list[str] = []

    for k in range(n):
        step_res = pack.step(cmd_current_a=-params.i_max_charge, dt=dt, mode="cc_cv")
        i_act[k] = step_res["actual_current_a"]
        v_cell0[k] = step_res["cell_v"][0]
        temp0[k] = step_res["cell_temp"][0]
        soc_true[k] = step_res["cell_soc"][0]
        states.append(str(step_res["state"]))

        i_m = i_act[k] + 0.150 + float(rng.normal(0.0, 0.015))
        v_m = v_cell0[k] + float(rng.normal(0.0, 0.005))
        ekf_out = ekf.step(i_m, v_m, dt=dt, temp_c=temp0[k])
        soc_ekf[k] = ekf_out["soc_est"]
        soc_std[k] = ekf_out["soc_std"]

    cc_soc = coulomb_counting_trace(i_act + 0.150, dt=dt, capacity_ah=params.capacity_ah, soc_init=0.40)
    idx = _decimate_indices(n, 300)
    return {
        "t": _round_list(t[idx], 1),
        "current_a": _round_list(i_act[idx], 3),
        "v_term": _round_list(v_cell0[idx], 4),
        "temp_c": _round_list(temp0[idx], 2),
        "soc_true_pct": _round_list(soc_true[idx] * 100.0, 2),
        "soc_ekf_pct": _round_list(soc_ekf[idx] * 100.0, 2),
        "soc_std_pct": _round_list(soc_std[idx] * 100.0, 3),
        "soc_cc_pct": _round_list(cc_soc[idx] * 100.0, 2),
        "fsm_state": [states[i] for i in idx],
    }


def _simulate_thermal_stress(params: CellParams, limits: BMSLimits, ekf_params: EKFParams) -> dict[str, Any]:
    dt = 1.0
    t, i_cmd = generate_thermal_stress_profile(duration_s=900.0, dt=dt)
    n = len(t)
    pack = Pack4S1PSimulator(
        initial_socs=(0.92, 0.91, 0.92, 0.90),
        soh_cells=(1.0, 0.99, 1.0, 0.98),
        params=params,
        limits=limits,
    )
    ekf = BatteryEKF(params=ekf_params, soc_init=0.72, soh=1.0)
    rng = np.random.default_rng(303)

    i_act = np.empty(n)
    v_cell0 = np.empty(n)
    temp0 = np.empty(n)
    derate = np.empty(n)
    soc_true = np.empty(n)
    soc_ekf = np.empty(n)
    soc_std = np.empty(n)
    states: list[str] = []

    for k in range(n):
        step_res = pack.step(cmd_current_a=float(i_cmd[k]), dt=dt, mode="discharge")
        i_act[k] = step_res["actual_current_a"]
        v_cell0[k] = step_res["cell_v"][0]
        temp0[k] = step_res["cell_temp"][0]
        derate[k] = step_res["derating_factor"] * 100.0
        soc_true[k] = step_res["cell_soc"][0]
        states.append(str(step_res["state"]))

        i_m = i_act[k] + 0.150 + float(rng.normal(0.0, 0.015))
        v_m = v_cell0[k] + float(rng.normal(0.0, 0.005))
        ekf_out = ekf.step(i_m, v_m, dt=dt, temp_c=temp0[k])
        soc_ekf[k] = ekf_out["soc_est"]
        soc_std[k] = ekf_out["soc_std"]

    cc_soc = coulomb_counting_trace(i_act + 0.150, dt=dt, capacity_ah=params.capacity_ah, soc_init=0.72)
    idx = _decimate_indices(n, 300)
    return {
        "t": _round_list(t[idx], 1),
        "current_a": _round_list(i_act[idx], 3),
        "v_term": _round_list(v_cell0[idx], 4),
        "temp_c": _round_list(temp0[idx], 2),
        "derate_pct": _round_list(derate[idx], 1),
        "soc_true_pct": _round_list(soc_true[idx] * 100.0, 2),
        "soc_ekf_pct": _round_list(soc_ekf[idx] * 100.0, 2),
        "soc_std_pct": _round_list(soc_std[idx] * 100.0, 3),
        "soc_cc_pct": _round_list(cc_soc[idx] * 100.0, 2),
        "fsm_state": [states[i] for i in idx],
    }


def _simulate_pack_4s_balancing(params: CellParams, limits: BMSLimits) -> dict[str, Any]:
    dt = 2.0
    n = 1200  # 2400 s
    pack = Pack4S1PSimulator(
        initial_socs=(0.86, 0.81, 0.88, 0.77),
        soh_cells=(1.0, 0.98, 1.0, 0.96),
        params=params,
        limits=limits,
    )
    t = np.arange(n, dtype=float) * dt
    cell_v = np.empty((n, 4))
    cell_soc = np.empty((n, 4))
    bleed_masks: list[list[bool]] = []
    v_spread_mv = np.empty(n)
    states: list[str] = []

    for k in range(n):
        step_res = pack.step(cmd_current_a=0.0, dt=dt, mode="balance")
        cell_v[k] = step_res["cell_v"]
        cell_soc[k] = np.asarray(step_res["cell_soc"]) * 100.0
        bleed_masks.append([bool(b) for b in step_res["bleed_mask"]])
        v_spread_mv[k] = step_res["v_spread"] * 1000.0
        states.append(str(step_res["state"]))

    idx = _decimate_indices(n, 300)
    return {
        "t": _round_list(t[idx], 1),
        "cell_v": [[round(float(v), 4) for v in cell_v[i]] for i in idx],
        "cell_soc_pct": [[round(float(z), 2) for z in cell_soc[i]] for i in idx],
        "bleed_mask": [bleed_masks[i] for i in idx],
        "v_spread_mv": _round_list(v_spread_mv[idx], 2),
        "fsm_state": [states[i] for i in idx],
    }


def export_web_bundle() -> Path:
    params = CellParams()
    limits = BMSLimits()
    ekf_params = EKFParams()

    # 1. 101-point OCV LUT
    soc_grid = np.linspace(0.0, 1.0, 101)
    ocv_grid = np.asarray(ocv_from_soc(soc_grid), dtype=float)
    docv_grid = np.asarray(docv_dsoc(soc_grid), dtype=float)

    # 2. Read benchmark results & C99 header
    bench_path = ROOT / "docs" / "benchmark_results.json"
    benchmarks: dict[str, Any] = {}
    if bench_path.exists():
        benchmarks = json.loads(bench_path.read_text(encoding="utf-8"))

    c99_path = ROOT / "c_export" / "bms_ekf_core.h"
    c99_header = c99_path.read_text(encoding="utf-8") if c99_path.exists() else ""

    # 3. Copy 01_*.png .. 05_*.png to web/assets/
    src_assets = ROOT / "docs" / "assets"
    dst_assets = ROOT / "web" / "assets"
    dst_assets.mkdir(parents=True, exist_ok=True)
    copied_files: list[str] = []
    if src_assets.exists():
        for png in sorted(src_assets.glob("0[1-5]_*.png")):
            shutil.copy2(png, dst_assets / png.name)
            copied_files.append(png.name)

    # Match figure catalog with actual copied PNG files
    figures: list[dict[str, str]] = []
    catalog_by_name = {f["file"]: f for f in FIGURE_CATALOG}
    for name in copied_files or [f["file"] for f in FIGURE_CATALOG]:
        if name in catalog_by_name:
            figures.append(catalog_by_name[name])
        else:
            figures.append({"file": name, "title": name.replace("_", " ").replace(".png", ""), "caption": ""})

    # 4. Pre-computed Python-verified trajectories for all 4 scenarios
    trajectories = {
        "ev_drive_cycle": _simulate_ev_drive_cycle(params, ekf_params),
        "cc_cv_charge": _simulate_cc_cv_charge(params, limits, ekf_params),
        "thermal_stress": _simulate_thermal_stress(params, limits, ekf_params),
        "pack_4s_balancing": _simulate_pack_4s_balancing(params, limits),
    }

    # Harmonize cell_params for both Python reference & live JS simulator
    cell_params_out = asdict(params)
    cell_params_out.update(
        {
            "r0_ohm": params.r0_nom,
            "r1_ohm": params.r1,
            "c1_f": params.c1,
            "r2_ohm": params.r2,
            "c2_f": params.c2,
            "c_th_j_per_k": params.c_th,
            "r_th_k_per_w": params.r_th,
            "t_ref_c": 25.0,
            "ea_over_r_k": ARRHENIUS_EA_OVER_R,
            "aging_r_coeff": AGING_R_COEFF,
            "v_ovp": limits.v_ovp,
            "v_uvp": limits.v_uvp,
            "v_cv": params.v_max,
            "t_derate_start_c": limits.t_derate_c,
            "t_otp_c": limits.t_otp_c,
            "r_bleed_ohm": limits.r_bleed_ohm,
            "bal_delta_v": limits.balance_thresh_v,
        }
    )

    ekf_params_out = asdict(ekf_params)
    ekf_params_out.update(
        {
            "q_v1": ekf_params.q_rc1,
            "q_v2": ekf_params.q_rc2,
            "p0_soc": 0.05,
            "p0_v1": 1e-4,
            "p0_v2": 1e-4,
        }
    )

    bundle = {
        "cell_params": cell_params_out,
        "ekf_params": ekf_params_out,
        "ocv_lut": {
            "soc": _round_list(soc_grid, 4),
            "ocv": _round_list(ocv_grid, 6),
            "docv": _round_list(docv_grid, 6),
        },
        "benchmarks": benchmarks,
        "c99_header": c99_header,
        "figures": figures,
        "trajectories": trajectories,
    }

    out_path = ROOT / "web" / "data" / "bms_bundle.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    print(f"[export_web_bundle] Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    print(f"[export_web_bundle] Copied {len(copied_files)} PNG assets to {dst_assets}")
    return out_path


if __name__ == "__main__":
    export_web_bundle()
