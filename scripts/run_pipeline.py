#!/usr/bin/env python3
"""End-to-end BMS Digital Twin, EKF, Thermal FSM, 4S Balancing, RLS SoH & C99 Parity Pipeline.

Generates:
  - c_export/bms_ekf_core.h
  - docs/assets/01_ocv_and_ecm_response.png
  - docs/assets/02_ekf_vs_coulomb_counting.png
  - docs/assets/03_thermal_and_derating.png
  - docs/assets/04_4s_pack_balancing_and_fsm.png
  - docs/assets/05_soh_degradation_and_residuals.png
  - docs/benchmark_results.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np

from bms_twin.bms_fsm import BMSLimits, BMSState, Pack4S1PSimulator
from bms_twin.c_exporter import export_bms_c99, verify_ekf_c99_parity
from bms_twin.cell_model import (
    CellParams,
    LiIonCell2RC,
    docv_dsoc,
    generate_ev_drive_cycle,
    generate_thermal_stress_profile,
    ocv_from_soc,
    r0_at_temp,
)
from bms_twin.ekf import (
    BatteryEKF,
    EKFParams,
    RLSSoHEstimator,
    compute_mae,
    compute_max_error,
    compute_rmse,
    coulomb_counting_trace,
)
from bms_twin.visualize import (
    plot_4s_balancing_and_fsm,
    plot_ekf_vs_coulomb,
    plot_ocv_and_ecm,
    plot_soh_and_residuals,
    plot_thermal_and_derating,
)


def _to_jsonable(obj: object) -> object:
    """Recursively convert NumPy/Path objects to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def run_hppc_pulse_characterization(cell_params: CellParams) -> dict[str, np.ndarray]:
    """Run a 300 s multi-pulse discharge/rest/regen test on the 2-RC ECM."""
    dt = 1.0
    n_steps = 300
    t_pulse = np.arange(n_steps, dtype=float) * dt
    i_pulse = np.zeros(n_steps, dtype=float)
    i_pulse[30:90] = 7.0      # 2C discharge pulse
    i_pulse[150:190] = -3.5   # 1C regen charge pulse
    i_pulse[230:270] = 5.25   # 1.5C discharge pulse

    cell = LiIonCell2RC(params=cell_params, soc_init=0.80, temp_init=25.0, soh=1.0)
    v_pulse = np.zeros(n_steps, dtype=float)
    for k in range(n_steps):
        out = cell.step(float(i_pulse[k]), dt)
        v_pulse[k] = out["v_term"]

    return {"t_pulse": t_pulse, "i_pulse": i_pulse, "v_pulse": v_pulse}


def run_ev_ekf_benchmark(cell_params: CellParams, seed: int = 42) -> dict[str, object]:
    """Run EV drive-cycle simulation comparing EKF vs Coulomb Counting under sensor errors."""
    dt = 1.0
    t, i_true = generate_ev_drive_cycle(duration_s=1800.0, dt=dt, seed=seed)
    n = len(t)

    soc_true_init = 0.85
    soc_init_error = -0.20  # 20% initial SoC error (est starts at 65% vs true 85%)
    soc_est_init = soc_true_init + soc_init_error
    current_bias_a = 0.150  # +150 mA current sensor bias
    voltage_noise_std_v = 0.005  # 5 mV voltage sensor noise
    current_noise_std_a = 0.020  # 20 mA current measurement noise

    cell = LiIonCell2RC(params=cell_params, soc_init=soc_true_init, temp_init=25.0, soh=1.0)
    soc_true = np.zeros(n, dtype=float)
    v_true = np.zeros(n, dtype=float)
    temp_true = np.zeros(n, dtype=float)
    for k in range(n):
        out = cell.step(float(i_true[k]), dt)
        soc_true[k] = out["soc"]
        v_true[k] = out["v_term"]
        temp_true[k] = out["temp_c"]

    rng = np.random.default_rng(seed + 101)
    i_meas = i_true + current_bias_a + rng.normal(0.0, current_noise_std_a, size=n)
    v_meas = v_true + rng.normal(0.0, voltage_noise_std_v, size=n)

    ekf_params = EKFParams(
        capacity_ah=cell_params.capacity_ah,
        r0_nom=cell_params.r0_nom,
        r1=cell_params.r1,
        c1=cell_params.c1,
        r2=cell_params.r2,
        c2=cell_params.c2,
        q_soc=2e-6,
        q_rc1=1e-6,
        q_rc2=1e-6,
        r_meas=max(voltage_noise_std_v**2, 2.5e-5),
    )

    ekf = BatteryEKF(
        params=ekf_params,
        soc_init=soc_est_init,
        soh=1.0,
        ocv_fn=ocv_from_soc,
        docv_fn=docv_dsoc,
        r0_temp_fn=lambda r0_n, tc: float(r0_at_temp(r0_n, tc, 1.0)),
        p_init=np.diag([0.04, 1e-4, 1e-4]),
    )
    ekf_trace = ekf.run_trace(i_meas, v_meas, dt=dt, temps=temp_true)

    soc_cc = coulomb_counting_trace(
        currents=i_meas,
        dt=dt,
        capacity_ah=cell_params.capacity_ah,
        soc_init=soc_est_init,
    )

    ss_start = int(0.15 * n)  # Steady-state window after initial convergence
    metrics = {
        "duration_s": float(t[-1]),
        "dt_s": dt,
        "initial_soc_true": soc_true_init,
        "initial_soc_est": soc_est_init,
        "initial_soc_error_pct": abs(soc_init_error) * 100.0,
        "current_bias_ma": current_bias_a * 1000.0,
        "voltage_noise_mv": voltage_noise_std_v * 1000.0,
        "ekf_rmse_full_pct": compute_rmse(soc_true, ekf_trace["soc_est"]) * 100.0,
        "ekf_rmse_steady_state_pct": compute_rmse(soc_true[ss_start:], ekf_trace["soc_est"][ss_start:]) * 100.0,
        "ekf_mae_steady_state_pct": compute_mae(soc_true[ss_start:], ekf_trace["soc_est"][ss_start:]) * 100.0,
        "ekf_max_err_steady_state_pct": compute_max_error(soc_true[ss_start:], ekf_trace["soc_est"][ss_start:]) * 100.0,
        "coulomb_counting_rmse_full_pct": compute_rmse(soc_true, soc_cc) * 100.0,
        "coulomb_counting_final_err_pct": float(abs(soc_cc[-1] - soc_true[-1]) * 100.0),
        "innovation_mean_mv": float(np.mean(ekf_trace["innovation"]) * 1000.0),
        "innovation_std_mv": float(np.std(ekf_trace["innovation"]) * 1000.0),
    }

    return {
        "t": t,
        "i_true": i_true,
        "i_meas": i_meas,
        "v_meas": v_meas,
        "temp_true": temp_true,
        "soc_true": soc_true,
        "soc_ekf": ekf_trace["soc_est"],
        "soc_std": ekf_trace["soc_std"],
        "innovations": ekf_trace["innovation"],
        "soc_cc": soc_cc,
        "ekf_params": ekf_params,
        "soc_est_init": soc_est_init,
        "metrics": metrics,
    }


def run_thermal_stress_benchmark(cell_params: CellParams) -> dict[str, object]:
    """Run high-C thermal stress test through the 4S1P BMS FSM to verify derating & OTP."""
    dt = 1.0
    t, i_cmd = generate_thermal_stress_profile(duration_s=900.0, dt=dt)
    limits = BMSLimits()
    pack = Pack4S1PSimulator(
        initial_socs=(0.92, 0.92, 0.92, 0.92),
        soh_cells=(1.0, 1.0, 1.0, 1.0),
        params=cell_params,
        limits=limits,
    )

    n = len(t)
    temp_max = np.zeros(n, dtype=float)
    i_actual = np.zeros(n, dtype=float)
    derating_arr = np.zeros(n, dtype=float)
    states: list[str] = []

    for k in range(n):
        out = pack.step(float(i_cmd[k]), dt=dt, mode="auto")
        temp_max[k] = float(np.max(out["cell_temp"]))
        i_actual[k] = float(out["actual_current_a"])
        derating_arr[k] = float(out["derating_factor"])
        state_val = out["state"]
        states.append(state_val.name if isinstance(state_val, BMSState) else str(state_val))

    derated_steps = int(np.sum(derating_arr < 0.999))
    otp_triggered = any("OTP" in s or "FAULT" in s for s in states)

    return {
        "t": t,
        "temp_c": temp_max,
        "current_cmd": i_cmd,
        "current_actual": i_actual,
        "t_derate": limits.t_derate_c,
        "t_otp": limits.t_otp_c,
        "metrics": {
            "peak_temp_c": float(np.max(temp_max)),
            "t_derate_c": float(limits.t_derate_c),
            "t_otp_c": float(limits.t_otp_c),
            "derated_steps": derated_steps,
            "otp_fault_triggered": otp_triggered,
            "min_derating_factor": float(np.min(derating_arr)),
        },
    }


def run_4s_balancing_benchmark(cell_params: CellParams) -> dict[str, object]:
    """Run 4S1P passive bleed balancing demonstration."""
    limits = BMSLimits()
    pack = Pack4S1PSimulator(
        initial_socs=(0.86, 0.80, 0.84, 0.77),
        soh_cells=(1.0, 0.98, 1.0, 0.96),
        params=cell_params,
        limits=limits,
    )
    bal = pack.run_balancing_demo(duration_s=3600.0, dt=1.0)
    bleed_counts = np.sum(np.asarray(bal["bleed_mask"], dtype=float), axis=0)
    v_spread = np.asarray(bal["v_spread"], dtype=float)

    return {
        "t": bal["t"],
        "cell_v": bal["cell_v"],
        "v_spread": v_spread,
        "bleed_counts": bleed_counts,
        "metrics": {
            "initial_v_spread_mv": float(v_spread[0] * 1000.0),
            "final_v_spread_mv": float(v_spread[-1] * 1000.0),
            "spread_reduction_pct": float(
                (1.0 - v_spread[-1] / max(v_spread[0], 1e-9)) * 100.0
            ),
            "bleed_counts_per_cell": [int(c) for c in bleed_counts],
        },
    }


def run_rls_soh_benchmark(
    cell_params: CellParams, t: np.ndarray, i_drive: np.ndarray, seed: int = 77
) -> dict[str, object]:
    """Track an aging cell's increasing ohmic resistance R0 using online RLS."""
    n = len(t)
    dt = float(t[1] - t[0]) if n > 1 else 1.0
    rng = np.random.default_rng(seed)

    # Simulate progressive impedance growth (SoH 1.00 -> 0.88 over trace)
    soh_profile = np.linspace(1.0, 0.88, n)
    r0_true_arr = np.zeros(n, dtype=float)
    r0_est_arr = np.zeros(n, dtype=float)

    cell = LiIonCell2RC(params=cell_params, soc_init=0.82, temp_init=25.0, soh=1.0)
    rls = RLSSoHEstimator(
        r0_nom=cell_params.r0_nom,
        capacity_nom_ah=cell_params.capacity_ah,
        lam=0.988,
        min_delta_i=0.25,
        p_init=1.0,
    )

    prev_i = float(i_drive[0])
    prev_v = float(ocv_from_soc(0.82))
    for k in range(n):
        cell.soh = float(soh_profile[k])
        out = cell.step(float(i_drive[k]), dt)
        r0_true_arr[k] = float(out["r0"])
        v_meas_k = float(out["v_term"]) + float(rng.normal(0.0, 0.002))
        if k > 0:
            di = float(i_drive[k]) - prev_i
            dv = v_meas_k - prev_v
            rls.update(di, dv)
        r0_est_arr[k] = float(rls.r0_est)
        prev_i = float(i_drive[k])
        prev_v = v_meas_k

    soh_est_final = float(rls.estimate_soh_from_r0(r0_est_arr[-1]))
    r0_rmse_mohm = compute_rmse(r0_true_arr, r0_est_arr) * 1000.0

    return {
        "r0_true_arr": r0_true_arr,
        "r0_est_arr": r0_est_arr,
        "metrics": {
            "r0_initial_true_mohm": float(r0_true_arr[0] * 1000.0),
            "r0_final_true_mohm": float(r0_true_arr[-1] * 1000.0),
            "r0_final_est_mohm": float(r0_est_arr[-1] * 1000.0),
            "r0_tracking_rmse_mohm": float(r0_rmse_mohm),
            "final_soh_true": float(soh_profile[-1]),
            "final_soh_est": soh_est_final,
            "rls_update_count": int(rls.update_count),
        },
    }


def main() -> None:
    assets_dir = REPO_ROOT / "docs" / "assets"
    c_export_dir = REPO_ROOT / "c_export"
    results_path = REPO_ROOT / "docs" / "benchmark_results.json"

    assets_dir.mkdir(parents=True, exist_ok=True)
    c_export_dir.mkdir(parents=True, exist_ok=True)

    cell_params = CellParams()

    print("[1/6] Running OCV & 2-RC ECM HPPC pulse characterization...")
    soc_grid = np.linspace(0.0, 1.0, 201)
    ocv_grid = np.asarray(ocv_from_soc(soc_grid), dtype=float)
    docv_grid = np.asarray(docv_dsoc(soc_grid), dtype=float)
    hppc = run_hppc_pulse_characterization(cell_params)
    plot_ocv_and_ecm(
        soc_grid,
        ocv_grid,
        docv_grid,
        hppc["t_pulse"],
        hppc["v_pulse"],
        hppc["i_pulse"],
        assets_dir / "01_ocv_and_ecm_response.png",
    )

    print("[2/6] Running EV drive-cycle EKF vs. Coulomb Counting benchmark...")
    ev = run_ev_ekf_benchmark(cell_params, seed=42)
    plot_ekf_vs_coulomb(
        ev["t"],
        ev["soc_true"],
        ev["soc_ekf"],
        ev["soc_cc"],
        ev["soc_std"],
        assets_dir / "02_ekf_vs_coulomb_counting.png",
    )

    print("[3/6] Running high-C thermal stress, derating & OTP benchmark...")
    therm = run_thermal_stress_benchmark(cell_params)
    plot_thermal_and_derating(
        therm["t"],
        therm["temp_c"],
        therm["current_cmd"],
        therm["current_actual"],
        therm["t_derate"],
        therm["t_otp"],
        assets_dir / "03_thermal_and_derating.png",
    )

    print("[4/6] Running 4S1P passive balancing & safety FSM demo...")
    bal = run_4s_balancing_benchmark(cell_params)
    plot_4s_balancing_and_fsm(
        bal["t"],
        bal["cell_v"],
        bal["v_spread"],
        bal["bleed_counts"],
        assets_dir / "04_4s_pack_balancing_and_fsm.png",
    )

    print("[5/6] Running online RLS SoH R0 degradation tracking...")
    soh = run_rls_soh_benchmark(cell_params, ev["t"], ev["i_true"], seed=77)
    plot_soh_and_residuals(
        ev["t"],
        ev["innovations"],
        soh["r0_true_arr"],
        soh["r0_est_arr"],
        assets_dir / "05_soh_degradation_and_residuals.png",
    )

    print("[6/6] Exporting C99 EKF header and verifying gcc numerical parity...")
    ocv_lut_soc = np.linspace(0.0, 1.0, 101)
    ocv_lut_v = np.asarray(ocv_from_soc(ocv_lut_soc), dtype=float)
    export_meta = export_bms_c99(
        ekf_params=ev["ekf_params"],
        ocv_lut_soc=ocv_lut_soc,
        ocv_lut_v=ocv_lut_v,
        output_dir=c_export_dir,
    )
    parity_meta = verify_ekf_c99_parity(
        currents=ev["i_meas"],
        v_meas=ev["v_meas"],
        dt=1.0,
        temps=ev["temp_true"],
        ekf_params=ev["ekf_params"],
        soc_init=ev["soc_est_init"],
        ocv_fn=ocv_from_soc,
        docv_fn=docv_dsoc,
        output_dir=c_export_dir,
        soh=1.0,
        lut_points=101,
    )

    benchmark_results = {
        "ev_ekf_vs_coulomb": ev["metrics"],
        "thermal_stress_and_derating": therm["metrics"],
        "pack_4s1p_balancing": bal["metrics"],
        "rls_soh_tracking": soh["metrics"],
        "c99_export": _to_jsonable(export_meta),
        "c99_parity": _to_jsonable(parity_meta),
        "generated_assets": [
            "docs/assets/01_ocv_and_ecm_response.png",
            "docs/assets/02_ekf_vs_coulomb_counting.png",
            "docs/assets/03_thermal_and_derating.png",
            "docs/assets/04_4s_pack_balancing_and_fsm.png",
            "docs/assets/05_soh_degradation_and_residuals.png",
        ],
    }

    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(benchmark_results), fh, indent=2)

    print("\n=== BMS Digital Twin Pipeline Complete ===")
    print(
        f"EKF Steady-State RMSE: {ev['metrics']['ekf_rmse_steady_state_pct']:.3f}% "
        f"vs. Coulomb Counting Full RMSE: {ev['metrics']['coulomb_counting_rmse_full_pct']:.2f}%"
    )
    print(
        f"Thermal Peak: {therm['metrics']['peak_temp_c']:.2f} C | "
        f"Derated Steps: {therm['metrics']['derated_steps']} | "
        f"OTP Triggered: {therm['metrics']['otp_fault_triggered']}"
    )
    print(
        f"4S1P Spread: {bal['metrics']['initial_v_spread_mv']:.1f} mV -> "
        f"{bal['metrics']['final_v_spread_mv']:.1f} mV "
        f"({bal['metrics']['spread_reduction_pct']:.1f}% reduction)"
    )
    print(f"RLS R0 Tracking RMSE: {soh['metrics']['r0_tracking_rmse_mohm']:.2f} mOhm")
    print(f"Saved metrics to: {results_path}")


if __name__ == "__main__":
    main()
