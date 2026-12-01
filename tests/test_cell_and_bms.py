"""Comprehensive unit tests for cell_model.py and bms_fsm.py."""

from __future__ import annotations

import math
import unittest

import numpy as np

from bms_twin.bms_fsm import BMSLimits, BMSState, Pack4S1PSimulator
from bms_twin.cell_model import (
    CellParams,
    LiIonCell2RC,
    docv_dsoc,
    generate_ev_drive_cycle,
    generate_thermal_stress_profile,
    ocv_from_soc,
    r0_at_temp,
)


class TestCellModel(unittest.TestCase):
    """Tests for OCV curve, Arrhenius resistance, 2-RC electro-thermal cell, and profiles."""

    def test_ocv_curve_endpoints_and_monotonicity(self) -> None:
        v_empty = ocv_from_soc(0.0)
        v_full = ocv_from_soc(1.0)
        self.assertIsInstance(v_empty, float)
        self.assertIsInstance(v_full, float)
        self.assertAlmostEqual(v_empty, 3.00, places=3)
        self.assertAlmostEqual(v_full, 4.20, places=3)

        socs = np.linspace(0.0, 1.0, 201)
        ocvs = ocv_from_soc(socs)
        self.assertIsInstance(ocvs, np.ndarray)
        self.assertEqual(ocvs.shape, socs.shape)
        self.assertTrue(np.all(np.diff(ocvs) > 0.0), "OCV must be strictly increasing on [0, 1]")

        # Clamping outside [0, 1]
        self.assertAlmostEqual(ocv_from_soc(-0.2), v_empty, places=9)
        self.assertAlmostEqual(ocv_from_soc(1.5), v_full, places=9)

    def test_docv_dsoc_matches_numerical_derivative(self) -> None:
        socs = np.linspace(0.01, 0.99, 99)
        eps = 1e-6
        num_deriv = (ocv_from_soc(socs + eps) - ocv_from_soc(socs - eps)) / (2.0 * eps)
        ana_deriv = docv_dsoc(socs)

        self.assertIsInstance(ana_deriv, np.ndarray)
        self.assertTrue(np.all(ana_deriv > 0.0), "dOCV/dSoC must be strictly positive")
        np.testing.assert_allclose(ana_deriv, num_deriv, rtol=1e-5, atol=1e-6)

        # Scalar check at endpoints
        self.assertGreater(docv_dsoc(0.0), 0.0)
        self.assertGreater(docv_dsoc(1.0), 0.0)

    def test_r0_arrhenius_temperature_and_aging(self) -> None:
        r_nom = 0.032
        r_25 = r0_at_temp(r_nom, 25.0, soh=1.0)
        r_0 = r0_at_temp(r_nom, 0.0, soh=1.0)
        r_m10 = r0_at_temp(r_nom, -10.0, soh=1.0)
        r_45 = r0_at_temp(r_nom, 45.0, soh=1.0)
        r_aged = r0_at_temp(r_nom, 25.0, soh=0.8)

        self.assertAlmostEqual(r_25, r_nom, places=9)
        self.assertGreater(r_0, r_25)
        self.assertGreater(r_m10, r_0)
        self.assertLess(r_45, r_25)
        self.assertGreater(r_aged, r_25)

    def test_cell_sign_convention_discharge_and_charge(self) -> None:
        cell_dis = LiIonCell2RC(soc_init=0.5, temp_init=25.0)
        res_dis = cell_dis.step(current_a=3.5, dt=1.0)
        self.assertLess(res_dis["soc"], 0.5)
        self.assertLess(res_dis["v_term"], res_dis["ocv"])
        self.assertGreater(res_dis["v_rc1"], 0.0)
        self.assertGreater(res_dis["v_rc2"], 0.0)
        self.assertGreater(res_dis["p_loss_w"], 0.0)

        cell_chg = LiIonCell2RC(soc_init=0.5, temp_init=25.0)
        res_chg = cell_chg.step(current_a=-3.5, dt=1.0)
        self.assertGreater(res_chg["soc"], 0.5)
        self.assertGreater(res_chg["v_term"], res_chg["ocv"])
        self.assertLess(res_chg["v_rc1"], 0.0)
        self.assertLess(res_chg["v_rc2"], 0.0)
        self.assertGreater(res_chg["p_loss_w"], 0.0)

    def test_cell_coulomb_counting_and_soh_capacity(self) -> None:
        params = CellParams()
        cell_fresh = LiIonCell2RC(params=params, soc_init=0.80, soh=1.0)
        cell_aged = LiIonCell2RC(params=params, soc_init=0.80, soh=0.8)
        self.assertAlmostEqual(cell_fresh.q_eff_ah, 3.5, places=9)
        self.assertAlmostEqual(cell_aged.q_eff_ah, 2.8, places=9)

        # 1C (3.5 A) for 360 s = 0.35 Ah -> 10% SoC drop for fresh cell, 12.5% for 0.8 SoH cell
        for _ in range(360):
            cell_fresh.step(3.5, 1.0)
            cell_aged.step(3.5, 1.0)

        self.assertAlmostEqual(cell_fresh.soc, 0.70, places=6)
        self.assertAlmostEqual(cell_aged.soc, 0.675, places=6)

    def test_cell_rc_relaxation_time_constants(self) -> None:
        params = CellParams()
        cell = LiIonCell2RC(params=params, soc_init=0.7)
        # Apply a 10 s discharge pulse to excite both RC branches
        for _ in range(10):
            cell.step(5.0, 1.0)
        v1_start = cell.v_rc1
        v2_start = cell.v_rc2
        self.assertGreater(v1_start, 0.0)
        self.assertGreater(v2_start, 0.0)

        # Rest for 50 s and compare to exact exponential decay
        t_rest = 50.0
        for _ in range(50):
            cell.step(0.0, 1.0)

        expected_v1 = v1_start * math.exp(-t_rest / (params.r1 * params.c1))
        expected_v2 = v2_start * math.exp(-t_rest / (params.r2 * params.c2))
        self.assertAlmostEqual(cell.v_rc1, expected_v1, places=9)
        self.assertAlmostEqual(cell.v_rc2, expected_v2, places=9)

    def test_cell_thermal_heating_and_cooling(self) -> None:
        params = CellParams()
        cell = LiIonCell2RC(params=params, soc_init=0.9, temp_init=25.0)
        for _ in range(120):
            res = cell.step(10.5, 1.0)
            self.assertGreater(res["p_loss_w"], 0.0)
        t_hot = cell.temp_c
        self.assertGreater(t_hot, 35.0)

        # Rest and cool down toward ambient
        for _ in range(600):
            cell.step(0.0, 1.0)
        self.assertLess(cell.temp_c, t_hot)
        self.assertGreater(cell.temp_c, params.t_amb_c)

    def test_ev_drive_cycle_and_thermal_stress_generators(self) -> None:
        t1, i1 = generate_ev_drive_cycle(duration_s=1800.0, dt=1.0, seed=42)
        t2, i2 = generate_ev_drive_cycle(duration_s=1800.0, dt=1.0, seed=42)
        self.assertEqual(t1.shape, (1800,))
        self.assertEqual(i1.shape, (1800,))
        np.testing.assert_array_equal(t1, t2)
        np.testing.assert_array_equal(i1, i2)
        self.assertGreater(float(np.max(i1)), 4.5, "EV cycle should include acceleration bursts")
        self.assertLess(float(np.min(i1)), -0.8, "EV cycle should include regenerative braking")
        self.assertTrue(np.any(np.abs(i1) < 0.05), "EV cycle should include rest periods")

        ts, is_ = generate_thermal_stress_profile(duration_s=900.0, dt=1.0)
        self.assertEqual(ts.shape, (900,))
        self.assertEqual(is_.shape, (900,))
        self.assertAlmostEqual(float(np.max(is_)), 10.5, places=6)


class TestPack4S1PAndBMSFSM(unittest.TestCase):
    """Tests for 4S1P pack simulation, protections, thermal derating, CC-CV, and balancing."""

    def test_pack_step_schema_and_normal_discharge(self) -> None:
        pack = Pack4S1PSimulator()
        out = pack.step(3.5, dt=1.0, mode="auto")

        expected_keys = {
            "state",
            "pack_v",
            "cell_v",
            "cell_soc",
            "cell_temp",
            "actual_current_a",
            "bleed_mask",
            "v_spread",
            "derating_factor",
        }
        self.assertEqual(set(out.keys()), expected_keys)
        self.assertEqual(out["state"], BMSState.DISCHARGE)
        self.assertEqual(len(out["cell_v"]), 4)
        self.assertAlmostEqual(out["pack_v"], sum(out["cell_v"]), places=9)
        self.assertAlmostEqual(out["v_spread"], max(out["cell_v"]) - min(out["cell_v"]), places=9)
        self.assertAlmostEqual(out["actual_current_a"], 3.5, places=9)
        self.assertAlmostEqual(out["derating_factor"], 1.0, places=9)

    def test_bms_fault_ocp_discharge_and_charge(self) -> None:
        pack = Pack4S1PSimulator()

        # Discharge OCP (> 11.0 A)
        out_dis = pack.step(12.5, dt=1.0)
        self.assertEqual(out_dis["state"], BMSState.FAULT_OCP)
        self.assertEqual(out_dis["actual_current_a"], 0.0)

        # Latched until reset
        out_latched = pack.step(2.0, dt=1.0)
        self.assertEqual(out_latched["state"], BMSState.FAULT_OCP)
        self.assertEqual(out_latched["actual_current_a"], 0.0)

        pack.reset_faults()
        # Charge OCP (< -4.0 A)
        out_chg = pack.step(-5.0, dt=1.0)
        self.assertEqual(out_chg["state"], BMSState.FAULT_OCP)
        self.assertEqual(out_chg["actual_current_a"], 0.0)

    def test_bms_fault_uvp_and_ovp(self) -> None:
        # UVP test: very low SoC cell under heavy discharge
        pack_low = Pack4S1PSimulator(initial_socs=(0.02, 0.50, 0.50, 0.50))
        fault_seen = False
        for _ in range(30):
            out = pack_low.step(8.0, dt=1.0, mode="auto")
            if out["state"] == BMSState.FAULT_UVP:
                fault_seen = True
                break
        self.assertTrue(fault_seen, "Expected FAULT_UVP when weakest cell drops below v_uvp")

        # OVP test: nearly full cell pushed with unregulated charge
        pack_high = Pack4S1PSimulator(initial_socs=(0.99, 0.90, 0.90, 0.90))
        ovp_seen = False
        for _ in range(30):
            out = pack_high.step(-3.5, dt=1.0, mode="auto")
            if out["state"] == BMSState.FAULT_OVP:
                ovp_seen = True
                break
        self.assertTrue(ovp_seen, "Expected FAULT_OVP when highest cell exceeds v_ovp")

    def test_bms_thermal_derating_and_otp_under_stress(self) -> None:
        pack = Pack4S1PSimulator(
            initial_socs=(0.95, 0.95, 0.95, 0.95),
            soh_cells=(1.0, 0.98, 1.0, 0.96),
        )
        _, stress_i = generate_thermal_stress_profile(duration_s=900.0, dt=1.0)

        saw_derating = False
        max_temp = 25.0
        for i_cmd in stress_i:
            out = pack.step(float(i_cmd), dt=1.0, mode="auto")
            max_temp = max(max_temp, max(out["cell_temp"]))
            if 0.0 < out["derating_factor"] < 1.0:
                saw_derating = True

        self.assertTrue(saw_derating, f"Expected thermal derating above 45C (max temp={max_temp:.2f}C)")

        # Explicit OTP trigger verification when cell reaches >= 55C
        pack_hot = Pack4S1PSimulator(initial_socs=(0.8, 0.8, 0.8, 0.8))
        pack_hot.cells[0].temp_c = 55.5
        out_otp = pack_hot.step(5.0, dt=1.0, mode="auto")
        self.assertEqual(out_otp["state"], BMSState.FAULT_OTP)
        self.assertEqual(out_otp["actual_current_a"], 0.0)
        self.assertEqual(out_otp["derating_factor"], 0.0)

    def test_cc_cv_charge_transitions_and_taper(self) -> None:
        pack = Pack4S1PSimulator(
            initial_socs=(0.65, 0.62, 0.68, 0.60),
            soh_cells=(1.0, 0.98, 1.0, 0.96),
        )
        traj = pack.run_cc_cv_charge(dt=1.0, max_steps=7200)

        self.assertIn(BMSState.CHARGE_CC.value, traj["state"])
        self.assertIn(BMSState.CHARGE_CV.value, traj["state"])
        # No faults during controlled CC-CV charge
        for st in traj["state"]:
            self.assertFalse(st.startswith("FAULT_"), f"Unexpected fault during CC-CV: {st}")

        # Max cell voltage must remain below OVP threshold
        self.assertLess(float(np.max(traj["cell_v"])), pack.limits.v_ovp)

        # Current magnitude must taper during CV phase
        cv_indices = [idx for idx, s in enumerate(traj["state"]) if s == BMSState.CHARGE_CV.value]
        self.assertGreater(len(cv_indices), 10)
        i_cv_start = abs(float(traj["actual_current_a"][cv_indices[0]]))
        i_cv_end = abs(float(traj["actual_current_a"][cv_indices[-1]]))
        self.assertLess(i_cv_end, i_cv_start)

    def test_passive_balancing_reduces_voltage_spread(self) -> None:
        pack = Pack4S1PSimulator(
            initial_socs=(0.82, 0.78, 0.85, 0.76),
            soh_cells=(1.0, 0.98, 1.0, 0.96),
        )
        traj = pack.run_balancing_demo(duration_s=3600.0, dt=1.0)

        self.assertEqual(traj["t"].shape, (3600,))
        self.assertIn(BMSState.BALANCING.value, traj["state"])
        # Zero external pack current during passive balancing demo
        np.testing.assert_allclose(traj["actual_current_a"], 0.0, atol=1e-12)

        # Lowest cell (index 3, soc=0.76) should never bleed initially, highest (index 2) should bleed
        self.assertTrue(bool(traj["bleed_mask"][0, 2]))
        self.assertFalse(bool(traj["bleed_mask"][0, 3]))

        v_spread_initial = float(traj["v_spread"][0])
        v_spread_final = float(traj["v_spread"][-1])
        self.assertLess(v_spread_final, v_spread_initial * 0.75)


if __name__ == "__main__":
    unittest.main()
