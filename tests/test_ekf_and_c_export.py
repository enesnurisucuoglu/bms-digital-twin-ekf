"""Unit tests for BatteryEKF, Coulomb Counting, RLSSoHEstimator, and C99 export parity."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bms_twin.c_exporter import export_bms_c99, verify_ekf_c99_parity
from bms_twin.ekf import (
    BatteryEKF,
    EKFParams,
    RLSSoHEstimator,
    compute_mae,
    compute_max_error,
    compute_rmse,
    coulomb_counting_trace,
    default_docv,
    default_ocv,
    default_r0_at_temp,
)


def _simulate_2rc_plant(
    currents: np.ndarray,
    dt: float,
    params: EKFParams,
    soc_init: float = 0.8,
    temps: np.ndarray | None = None,
    soh: float = 1.0,
    v_noise_std: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Self-contained 2-RC Thevenin ground-truth plant for unit tests."""
    rng = np.random.default_rng(seed)
    i_arr = np.asarray(currents, dtype=np.float64)
    n = len(i_arr)
    t_arr = np.full(n, 25.0, dtype=np.float64) if temps is None else np.asarray(temps, dtype=np.float64)

    q_eff = 3600.0 * params.capacity_ah * soh
    alpha1 = float(np.exp(-dt / (params.r1 * params.c1)))
    alpha2 = float(np.exp(-dt / (params.r2 * params.c2)))

    soc = float(soc_init)
    v_rc1 = 0.0
    v_rc2 = 0.0

    soc_true = np.empty(n, dtype=np.float64)
    v_term = np.empty(n, dtype=np.float64)

    for k in range(n):
        i_k = float(i_arr[k])
        soc = float(np.clip(soc - (i_k * dt) / q_eff, 0.0, 1.0))
        v_rc1 = alpha1 * v_rc1 + params.r1 * (1.0 - alpha1) * i_k
        v_rc2 = alpha2 * v_rc2 + params.r2 * (1.0 - alpha2) * i_k
        r0 = default_r0_at_temp(params.r0_nom, float(t_arr[k]))
        v_clean = default_ocv(soc) - i_k * r0 - v_rc1 - v_rc2
        noise = float(rng.normal(0.0, v_noise_std)) if v_noise_std > 0.0 else 0.0
        soc_true[k] = soc
        v_term[k] = v_clean + noise

    return soc_true, v_term


class TestBatteryEKFAndCExport(unittest.TestCase):
    """Comprehensive tests for EKF, RLS SoH, and C99 embedded codegen/parity."""

    def test_default_ocv_monotonic_and_derivative_accuracy(self) -> None:
        socs = np.linspace(0.0, 1.0, 201)
        ocvs = np.array([default_ocv(float(s)) for s in socs])
        self.assertAlmostEqual(ocvs[0], 3.00, places=6)
        self.assertAlmostEqual(ocvs[-1], 4.20, places=6)
        self.assertTrue(np.all(np.diff(ocvs) > 0.0), "OCV(SoC) must be strictly monotonic.")

        eps = 1e-6
        for s in np.linspace(0.05, 0.95, 19):
            num_deriv = (default_ocv(float(s + eps)) - default_ocv(float(s - eps))) / (2.0 * eps)
            ana_deriv = default_docv(float(s))
            self.assertAlmostEqual(ana_deriv, num_deriv, places=5)
            self.assertGreater(ana_deriv, 0.0)

    def test_ekf_convergence_from_wrong_initial_soc_and_current_bias(self) -> None:
        params = EKFParams()
        dt = 1.0
        n_steps = 3600
        t = np.arange(n_steps, dtype=np.float64)

        # Dynamic EV-like current profile (discharge pulses + regen braking)
        i_true = (
            1.2
            + 1.8 * np.sin(2.0 * np.pi * t / 180.0)
            + 1.0 * np.sign(np.sin(2.0 * np.pi * t / 45.0))
        )
        soc_true, v_meas = _simulate_2rc_plant(
            i_true, dt=dt, params=params, soc_init=0.80, v_noise_std=0.005, seed=7
        )

        # Corrupt current sensor with +150 mA bias and start with 20% wrong SoC (0.60 vs 0.80)
        i_biased = i_true + 0.150
        soc_wrong_init = 0.60

        ekf = BatteryEKF(
            params=params,
            soc_init=soc_wrong_init,
            soh=1.0,
            ocv_fn=default_ocv,
            docv_fn=default_docv,
            r0_temp_fn=default_r0_at_temp,
        )
        ekf_res = ekf.run_trace(i_biased, v_meas, dt)
        cc_soc = coulomb_counting_trace(i_biased, dt, params.capacity_ah, soc_wrong_init)

        cc_final_err = abs(cc_soc[-1] - soc_true[-1])
        ekf_steady_rmse = compute_rmse(soc_true[300:], ekf_res["soc_est"][300:])
        cc_steady_rmse = compute_rmse(soc_true[300:], cc_soc[300:])

        # Coulomb Counting must drift > 10% due to 20% initial error + 150 mA bias
        self.assertGreater(cc_final_err, 0.10)
        self.assertGreater(cc_steady_rmse, 0.10)
        # EKF must converge to < 2% RMSE despite bias and wrong initial SoC
        self.assertLess(ekf_steady_rmse, 0.02)
        self.assertLess(ekf_steady_rmse, 0.15 * cc_steady_rmse)

    def test_ekf_joseph_form_covariance_symmetry_and_psd(self) -> None:
        params = EKFParams(r_meas=1e-6)  # Aggressive tiny R to stress numerical stability
        ekf = BatteryEKF(
            params=params,
            soc_init=0.5,
            ocv_fn=default_ocv,
            docv_fn=default_docv,
            r0_temp_fn=default_r0_at_temp,
        )
        rng = np.random.default_rng(123)
        for k in range(1000):
            i_k = float(3.0 * np.sin(k * 0.05))
            v_k = float(3.6 + 0.3 * rng.normal())
            res = ekf.step(i_k, v_k, dt=1.0, temp_c=25.0)
            P = ekf.P
            self.assertLess(float(np.max(np.abs(P - P.T))), 1e-12)
            eigvals = np.linalg.eigvalsh(P)
            self.assertTrue(np.all(eigvals >= -1e-15), f"Non-PSD eigenvalues at step {k}: {eigvals}")
            self.assertTrue(np.isfinite(res["soc_std"]) and res["soc_std"] >= 0.0)

    def test_ekf_step_output_keys_and_bounds(self) -> None:
        ekf = BatteryEKF(ocv_fn=default_ocv, docv_fn=default_docv, r0_temp_fn=default_r0_at_temp)
        out = ekf.step(current_a=2.0, v_meas=3.5, dt=1.0, temp_c=25.0)
        expected_keys = {"soc_est", "v_rc1_est", "v_rc2_est", "v_pred", "innovation", "soc_std"}
        self.assertEqual(set(out.keys()), expected_keys)

        # Extreme discharge should clamp SoC >= 0.0
        ekf.reset(soc_init=0.01)
        out_low = ekf.step(current_a=500.0, v_meas=2.5, dt=10.0, temp_c=25.0)
        self.assertGreaterEqual(out_low["soc_est"], 0.0)
        self.assertLessEqual(out_low["soc_est"], 1.0)

        # Extreme charge should clamp SoC <= 1.0
        ekf.reset(soc_init=0.99)
        out_high = ekf.step(current_a=-500.0, v_meas=4.5, dt=10.0, temp_c=25.0)
        self.assertGreaterEqual(out_high["soc_est"], 0.0)
        self.assertLessEqual(out_high["soc_est"], 1.0)

    def test_ekf_run_trace_matches_step_by_step_and_validates_lengths(self) -> None:
        params = EKFParams()
        i_arr = np.array([1.0, 2.0, -1.0, 0.5, 3.0], dtype=np.float64)
        _, v_arr = _simulate_2rc_plant(i_arr, dt=1.0, params=params, soc_init=0.7)

        ekf_a = BatteryEKF(params=params, soc_init=0.5, ocv_fn=default_ocv, docv_fn=default_docv)
        ekf_b = BatteryEKF(params=params, soc_init=0.5, ocv_fn=default_ocv, docv_fn=default_docv)

        trace = ekf_a.run_trace(i_arr, v_arr, dt=1.0)
        for k in range(len(i_arr)):
            step_res = ekf_b.step(float(i_arr[k]), float(v_arr[k]), dt=1.0)
            self.assertAlmostEqual(trace["soc_est"][k], step_res["soc_est"], places=12)
            self.assertAlmostEqual(trace["v_pred"][k], step_res["v_pred"], places=12)
            self.assertAlmostEqual(trace["innovation"][k], step_res["innovation"], places=12)
            self.assertAlmostEqual(trace["soc_std"][k], step_res["soc_std"], places=12)

        with self.assertRaises(ValueError):
            ekf_a.run_trace(i_arr, v_arr[:-1], dt=1.0)
        with self.assertRaises(ValueError):
            ekf_a.run_trace(i_arr, v_arr, dt=1.0, temps=np.ones(2))

    def test_ekf_temperature_compensation(self) -> None:
        params = EKFParams()
        dt = 1.0
        n = 400
        i_arr = 2.5 * np.sign(np.sin(np.arange(n) * 0.1))
        temps_cold = np.full(n, 0.0, dtype=np.float64)
        soc_true, v_meas = _simulate_2rc_plant(
            i_arr, dt=dt, params=params, soc_init=0.75, temps=temps_cold
        )

        ekf_comp = BatteryEKF(
            params=params,
            soc_init=0.75,
            ocv_fn=default_ocv,
            docv_fn=default_docv,
            r0_temp_fn=default_r0_at_temp,
        )
        ekf_uncomp = BatteryEKF(
            params=params,
            soc_init=0.75,
            ocv_fn=default_ocv,
            docv_fn=default_docv,
            r0_temp_fn=default_r0_at_temp,
        )

        res_comp = ekf_comp.run_trace(i_arr, v_meas, dt=dt, temps=temps_cold)
        res_uncomp = ekf_uncomp.run_trace(i_arr, v_meas, dt=dt, temps=np.full(n, 25.0))

        rmse_comp = compute_rmse(soc_true, res_comp["soc_est"])
        rmse_uncomp = compute_rmse(soc_true, res_uncomp["soc_est"])
        self.assertLess(rmse_comp, 1e-4)
        self.assertLess(rmse_comp, rmse_uncomp)

    def test_coulomb_counting_baseline_exactness(self) -> None:
        # 3.5 A constant discharge for 1800 s on a 3.5 Ah cell = exactly 0.50 SoC drop
        currents = np.full(1800, 3.5, dtype=np.float64)
        cc = coulomb_counting_trace(currents, dt=1.0, capacity_ah=3.5, soc_init=0.80)
        self.assertAlmostEqual(cc[-1], 0.30, places=9)

        # Clamping at 0.0
        cc_empty = coulomb_counting_trace(np.full(4000, 3.5), dt=1.0, capacity_ah=3.5, soc_init=0.50)
        self.assertAlmostEqual(cc_empty[-1], 0.0, places=9)

    def test_rls_soh_estimator_tracks_resistance_growth_and_soh(self) -> None:
        r0_nom = 0.032
        rls = RLSSoHEstimator(r0_nom=r0_nom, capacity_nom_ah=3.5, lam=0.98)
        rng = np.random.default_rng(99)

        # Small current step below threshold should not alter estimate
        before = rls.r0_est
        rls.update(delta_i=0.01, delta_v=-0.5)
        self.assertEqual(rls.r0_est, before)

        # Phase 1: Aged cell with R0 = 1.25 * R0_nom = 0.040 Ohm -> expected SoH = 0.90
        r0_aged_1 = 0.040
        for _ in range(150):
            di = float(rng.choice([-4.0, -2.5, 2.5, 4.0]))
            dv = -r0_aged_1 * di + float(rng.normal(0.0, 0.002))
            rls.update(di, dv)

        self.assertAlmostEqual(rls.r0_est, r0_aged_1, delta=0.002)
        self.assertAlmostEqual(rls.estimate_soh_from_r0(rls.r0_est), 0.90, delta=0.025)

        # Phase 2: EoL cell with R0 = 1.50 * R0_nom = 0.048 Ohm -> expected SoH = 0.80
        r0_aged_2 = 0.048
        for _ in range(250):
            di = float(rng.choice([-4.0, -2.5, 2.5, 4.0]))
            dv = -r0_aged_2 * di + float(rng.normal(0.0, 0.002))
            rls.update(di, dv)

        self.assertAlmostEqual(rls.r0_est, r0_aged_2, delta=0.003)
        self.assertAlmostEqual(rls.estimate_soh_from_r0(rls.r0_est), 0.80, delta=0.03)

    def test_error_metrics(self) -> None:
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.0, 2.5, 2.5, 5.0])
        # errors: [0.0, -0.5, 0.5, -1.0]
        self.assertAlmostEqual(compute_rmse(y_true, y_pred), np.sqrt((0 + 0.25 + 0.25 + 1.0) / 4.0))
        self.assertAlmostEqual(compute_mae(y_true, y_pred), 0.5)
        self.assertAlmostEqual(compute_max_error(y_true, y_pred), 1.0)

    def test_c99_export_footprint_and_strict_gcc_compile(self) -> None:
        params = EKFParams()
        lut_soc = np.linspace(0.0, 1.0, 101)
        lut_v = np.array([default_ocv(float(s)) for s in lut_soc])

        with tempfile.TemporaryDirectory() as tmpdir:
            info = export_bms_c99(params, lut_soc, lut_v, tmpdir)
            self.assertTrue(Path(str(info["header_path"])).is_file())
            self.assertTrue(Path(str(info["harness_path"])).is_file())
            self.assertGreater(int(info["flash_bytes"]), 0)
            self.assertLess(int(info["flash_bytes"]), 2048)
            self.assertEqual(int(info["ram_bytes"]), 52)

            bin_path = Path(tmpdir) / "parity_bin"
            cmd = [
                "gcc",
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wdouble-promotion",
                str(info["harness_path"]),
                "-o",
                str(bin_path),
                "-lm",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"GCC failed:\n{res.stderr}")

    def test_c99_parity_float32_vs_python_float64(self) -> None:
        params = EKFParams()
        dt = 1.0
        n = 600
        t = np.arange(n, dtype=np.float64)
        currents = 1.5 + 2.0 * np.sin(2.0 * np.pi * t / 120.0) + 0.8 * np.cos(2.0 * np.pi * t / 37.0)
        temps = 25.0 + 15.0 * np.sin(2.0 * np.pi * t / 400.0)

        _, v_meas = _simulate_2rc_plant(
            currents, dt=dt, params=params, soc_init=0.82, temps=temps, v_noise_std=0.003, seed=21
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            report = verify_ekf_c99_parity(
                currents=currents,
                v_meas=v_meas,
                dt=dt,
                temps=temps,
                ekf_params=params,
                soc_init=0.62,
                ocv_fn=default_ocv,
                docv_fn=default_docv,
                output_dir=tmpdir,
            )

        self.assertTrue(report["compiled"])
        self.assertEqual(report["num_steps"], n)
        self.assertLess(float(report["max_soc_diff"]), 1e-3)
        self.assertLess(float(report["rmse_soc_diff"]), 5e-4)
        self.assertLess(float(report["max_v_pred_diff"]), 2e-3)

    def test_c99_safety_fault_checker_ovp_uvp_ocp_otp(self) -> None:
        params = EKFParams()
        lut_soc = np.linspace(0.0, 1.0, 101)
        lut_v = np.array([default_ocv(float(s)) for s in lut_soc])

        with tempfile.TemporaryDirectory() as tmpdir:
            export_bms_c99(params, lut_soc, lut_v, tmpdir)
            test_c = Path(tmpdir) / "test_faults.c"
            test_bin = Path(tmpdir) / "test_faults"
            test_c.write_text(
                """
#include <assert.h>
#include "bms_ekf_core.h"

int main(void) {
    assert(bms_check_fault(3.70f, 2.0f, 25.0f, NULL) == BMS_FAULT_NONE);
    assert((bms_check_fault(4.30f, 0.0f, 25.0f, NULL) & BMS_FAULT_OVP) != 0u);
    assert((bms_check_fault(2.70f, 0.0f, 25.0f, NULL) & BMS_FAULT_UVP) != 0u);
    assert((bms_check_fault(3.60f, 12.0f, 25.0f, NULL) & BMS_FAULT_OCP_DISCHARGE) != 0u);
    assert((bms_check_fault(3.60f, -6.0f, 25.0f, NULL) & BMS_FAULT_OCP_CHARGE) != 0u);
    assert((bms_check_fault(3.60f, 1.0f, 65.0f, NULL) & BMS_FAULT_OTP) != 0u);
    assert((bms_check_fault(3.60f, 1.0f, -15.0f, NULL) & BMS_FAULT_UTP) != 0u);
    return 0;
}
""",
                encoding="utf-8",
            )
            comp = subprocess.run(
                [
                    "gcc",
                    "-std=c99",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wdouble-promotion",
                    str(test_c),
                    "-o",
                    str(test_bin),
                    "-lm",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, f"GCC failed:\n{comp.stderr}")
            run = subprocess.run([str(test_bin)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"Fault assertion failed:\n{run.stderr}")


if __name__ == "__main__":
    unittest.main()
