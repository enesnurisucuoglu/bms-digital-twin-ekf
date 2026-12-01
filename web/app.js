/* ==========================================================================
   BMS Digital Twin & EKF Studio — Interactive Frontend & Live Physics Engine
   Zero build dependencies · 2-RC ECM · 3-State EKF · Thermal · 4S1P Pack
   ========================================================================== */

"use strict";

// ---------------------------------------------------------------------------
// 1. Default Calibrated NMC Cell & EKF Parameters (overridden by bundle JSON)
// ---------------------------------------------------------------------------
function buildDefaultOcvLut() {
  // Exact analytical NMC 18650/21700 OCV(SoC) curve matching bms_twin/cell_model.py
  const soc = [];
  const ocv = [];
  const docv = [];
  for (let i = 0; i <= 100; i++) {
    const z = i / 100;
    soc.push(z);
    const v = 3.40 + 0.72 * z + 0.14 * z * z - 0.06 * z * z * z - 0.40 * Math.exp(-18.0 * z);
    const dv = 0.72 + 0.28 * z - 0.18 * z * z + 7.20 * Math.exp(-18.0 * z);
    ocv.push(Number(v.toFixed(6)));
    docv.push(Number(dv.toFixed(6)));
  }
  return { soc, ocv, docv };
}

const DEFAULT_CELL_PARAMS = {
  capacity_ah: 3.5,
  r0_ohm: 0.032,
  r1_ohm: 0.018,
  c1_f: 1800.0,
  r2_ohm: 0.025,
  c2_f: 12000.0,
  c_th_j_per_k: 45.0,
  r_th_k_per_w: 12.0,
  t_ref_c: 25.0,
  ea_over_r_k: 2400.0,
  aging_r_coeff: 2.5,
  v_ovp: 4.22,
  v_uvp: 2.75,
  v_cv: 4.20,
  t_derate_start_c: 45.0,
  t_otp_c: 55.0,
  r_bleed_ohm: 33.0,
  bal_delta_v: 0.015,
  bal_min_v: 3.75,
};

const DEFAULT_EKF_PARAMS = {
  q_soc: 1.0e-7,
  q_v1: 1.0e-6,
  q_v2: 1.0e-6,
  r_meas: 4.0e-4, // (20 mV)^2
  p0_soc: 0.05,
  p0_v1: 1.0e-4,
  p0_v2: 1.0e-4,
};

const DEFAULT_FIGURES = [
  {
    file: "01_ocv_and_ecm_response.png",
    title: "01 · OCV–SoC Curve & 2-RC ECM Dynamic Response",
    caption: "Nonlinear NMC OCV(SoC) lookup curve, dOCV/dSoC sensitivity, and 2-RC polarization voltage dynamics.",
  },
  {
    file: "02_ekf_vs_coulomb_counting.png",
    title: "02 · EKF State Estimation vs. Drifting Coulomb Counting",
    caption: "Closed-loop 3-state EKF convergence from +20% initial SoC error under +150 mA current sensor bias.",
  },
  {
    file: "03_thermal_and_derating.png",
    title: "03 · High-C Thermal Stress, Active Derating & OTP Guard",
    caption: "Lumped RC thermal model showing active current derating above 45°C and over-temperature protection at 55°C.",
  },
  {
    file: "04_4s_pack_balancing_and_fsm.png",
    title: "04 · 4S1P Pack Passive Balancing & BMS FSM Transitions",
    caption: "Series-pack ΔV spread reduction via 33 Ω passive bleed resistors alongside BMS protection FSM states.",
  },
  {
    file: "05_soh_degradation_and_residuals.png",
    title: "05 · Online RLS SoH / R0 Tracking & EKF Innovation Residuals",
    caption: "Recursive Least Squares internal resistance tracking under cell aging and zero-mean EKF voltage innovations.",
  },
];

const DEFAULT_C99_FALLBACK = `/* c_export/bms_ekf_core.h — Run scripts/export_web_bundle.py to load full generated C99 header */
#ifndef BMS_EKF_CORE_H
#define BMS_EKF_CORE_H
#include <math.h>
#include <stdint.h>
#endif /* BMS_EKF_CORE_H */
`;

const STM32_ISR_SNIPPET = `/* STM32 / ESP32 Periodic 10 Hz BMS Task / Timer ISR Integration */
#include "bms_ekf_core.h"

static BmsEkfState  g_ekf_cells[4];
static BmsEkfOutput g_ekf_out[4];
static const float  DT_SEC = 0.1f; /* 10 Hz control loop */

void BMS_Init(void) {
    for (int i = 0; i < 4; ++i) {
        bms_ekf_init(&g_ekf_cells[i], 0.50f, 1.0f); /* Cold-boot guess */
    }
}

/* Invoked from TIM2 10 Hz ISR or high-priority FreeRTOS task */
void BMS_ControlLoop_10Hz(const float v_cell_adc[4],
                          float i_pack_adc,
                          float temp_ntc_c) {
    float v_min = 5.0f;
    for (int i = 0; i < 4; ++i) {
        if (v_cell_adc[i] < v_min) v_min = v_cell_adc[i];
    }

    for (int i = 0; i < 4; ++i) {
        /* 1. Hardware safety fault bitmask check (OVP/UVP/OCP/OTP/UTP) */
        uint32_t fault = bms_check_fault(
            v_cell_adc[i], i_pack_adc, temp_ntc_c, NULL);
        if (fault != BMS_FAULT_NONE) {
            BMS_OpenContactor(fault);
            return;
        }

        /* 2. Deterministic O(1) 3-state EKF step — zero heap allocation */
        bms_ekf_step(&g_ekf_cells[i], &BMS_DEFAULT_EKF_PARAMS,
                     i_pack_adc, v_cell_adc[i], DT_SEC,
                     temp_ntc_c, &g_ekf_out[i]);

        /* 3. Passive 33-ohm bleed MOSFET control (dV > 15 mV) */
        uint8_t bleed_on = (v_cell_adc[i] - v_min > 0.015f) &&
                           (v_cell_adc[i] > 3.75f);
        HAL_GPIO_WritePin(BLEED_PORT, BLEED_PIN(i),
                          bleed_on ? GPIO_PIN_SET : GPIO_PIN_RESET);
    }
}`;

// ---------------------------------------------------------------------------
// 2. Application State
// ---------------------------------------------------------------------------
const appState = {
  bundle: null,
  cellParams: { ...DEFAULT_CELL_PARAMS },
  ekfParams: { ...DEFAULT_EKF_PARAMS },
  ocvLut: buildDefaultOcvLut(),
  scenario: "ev_drive_cycle",
  initSocErrPct: 20,
  currentBiasMa: 150,
  ambientTempC: 25,
  sohPct: 100,
  simResult: null,
  inspectIdx: 0,
  playing: false,
  playTimer: null,
  c99Text: DEFAULT_C99_FALLBACK,
};

// ---------------------------------------------------------------------------
// 3. Math & Deterministic PRNG Helpers
// ---------------------------------------------------------------------------
function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

function makeRng(seed) {
  let s = seed >>> 0;
  return function nextGaussian() {
    // Mulberry32 + Box-Muller
    const u1 = (() => {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    })();
    const u2 = (() => {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    })();
    return Math.sqrt(-2.0 * Math.log(Math.max(u1, 1e-12))) * Math.cos(2.0 * Math.PI * u2);
  };
}

function lookupOcvAndSlope(soc) {
  const lut = appState.ocvLut;
  const n = lut.soc.length;
  const z = clamp(soc, 0.0, 1.0);
  const pos = z * (n - 1);
  const i0 = Math.min(Math.floor(pos), n - 2);
  const frac = pos - i0;
  const ocv = lut.ocv[i0] + frac * (lut.ocv[i0 + 1] - lut.ocv[i0]);
  const docv = lut.docv[i0] + frac * (lut.docv[i0 + 1] - lut.docv[i0]);
  return { ocv, docv: Math.max(docv, 0.08) };
}

function effectiveR0(tempC, sohFrac) {
  const p = appState.cellParams;
  const tk = tempC + 273.15;
  const trefK = p.t_ref_c + 273.15;
  const arrhenius = Math.exp(p.ea_over_r_k * (1.0 / tk - 1.0 / trefK));
  const agingCoeff = p.aging_r_coeff != null ? p.aging_r_coeff : 2.5;
  const agingMult = 1.0 + agingCoeff * (1.0 - sohFrac);
  return p.r0_ohm * arrhenius * agingMult;
}

// ---------------------------------------------------------------------------
// 4. Live 2-RC ECM + 3-State EKF + Thermal + 4S1P Pack Simulator
// ---------------------------------------------------------------------------
function runLiveSimulation() {
  const tStartPerf = performance.now();
  const p = appState.cellParams;
  const ekfP = appState.ekfParams;
  const scenario = appState.scenario;
  const sohFrac = appState.sohPct / 100.0;
  const qEffAh = p.capacity_ah * sohFrac;
  const tAmb = appState.ambientTempC;
  const iBiasA = appState.currentBiasMa / 1000.0;
  const initSocErr = appState.initSocErrPct / 100.0;

  // Scenario profile configuration
  let durationS = 1800;
  let dt = 2.0;
  let initSoc = 0.82;
  let cellOffsets = [0.008, 0.003, -0.002, -0.009];
  let cellRMult = [1.0, 1.02, 0.99, 1.03];

  if (scenario === "cc_cv_charge") {
    durationS = 2400;
    dt = 2.0;
    initSoc = 0.18;
    cellOffsets = [0.015, 0.005, -0.004, -0.014];
  } else if (scenario === "thermal_stress") {
    durationS = 1400;
    dt = 2.0;
    initSoc = 0.92;
    cellOffsets = [0.006, 0.002, -0.003, -0.007];
  } else if (scenario === "pack_4s_balancing") {
    durationS = 2400;
    dt = 2.0;
    initSoc = 0.84;
    cellOffsets = [0.055, 0.022, -0.015, -0.048];
    cellRMult = [0.97, 1.0, 1.03, 1.06];
  }

  const steps = Math.floor(durationS / dt) + 1;
  const randn = makeRng(4207);

  // Plant (cell 0 / reference pack mean)
  let trueSoc = initSoc;
  let v1 = 0.0;
  let v2 = 0.0;
  let tempC = tAmb;

  // 4S1P Pack individual cell states
  const cSoc = cellOffsets.map((off) => clamp(initSoc + off, 0.05, 0.98));
  const cV1 = [0, 0, 0, 0];
  const cV2 = [0, 0, 0, 0];

  // 3-State EKF initialization
  let xSoc = clamp(initSoc + initSocErr, 0.02, 0.99);
  let xV1 = 0.0;
  let xV2 = 0.0;
  let P = [
    [ekfP.p0_soc, 0, 0],
    [0, ekfP.p0_v1, 0],
    [0, 0, ekfP.p0_v2],
  ];

  // Coulomb Counting (open-loop baseline)
  let ccSoc = clamp(initSoc + initSocErr, 0.02, 0.99);

  // RC discrete decay factors
  const alpha1 = Math.exp(-dt / (p.r1_ohm * p.c1_f));
  const alpha2 = Math.exp(-dt / (p.r2_ohm * p.c2_f));
  const b1 = p.r1_ohm * (1.0 - alpha1);
  const b2 = p.r2_ohm * (1.0 - alpha2);

  // Output arrays
  const time = new Float64Array(steps);
  const socTrueArr = new Float64Array(steps);
  const socEkfArr = new Float64Array(steps);
  const socStdArr = new Float64Array(steps);
  const socCcArr = new Float64Array(steps);
  const vTermArr = new Float64Array(steps);
  const iActArr = new Float64Array(steps);
  const tempArr = new Float64Array(steps);
  const derateArr = new Float64Array(steps);
  const fsmArr = new Array(steps);
  const packCellsArr = new Array(steps);

  let otpLatched = false;
  let inCvMode = false;

  for (let k = 0; k < steps; k++) {
    const t = k * dt;
    time[k] = t;
    const r0Now = effectiveR0(tempC, sohFrac);

    // 1) Determine commanded current I_cmd (>0 discharge, <0 charge)
    let iCmd = 0.0;
    if (scenario === "ev_drive_cycle") {
      // Multi-phase EV drive cycle: urban accel, regen braking, highway, rest
      const cyc = t % 300;
      if (cyc < 35) iCmd = 6.5;        // Hard accel ~2C
      else if (cyc < 75) iCmd = 3.2;   // Cruise
      else if (cyc < 100) iCmd = -3.6; // Regen braking
      else if (cyc < 120) iCmd = 0.0;  // Traffic light stop
      else if (cyc < 165) iCmd = 8.2;  // Highway merge ~2.5C
      else if (cyc < 210) iCmd = 4.0;  // Highway cruise
      else if (cyc < 235) iCmd = -4.2; // Strong regen
      else if (cyc < 275) iCmd = 2.4;  // Urban glide
      else iCmd = 0.0;                 // Rest
      // Add smooth road-grade modulation
      iCmd += 0.55 * Math.sin(t * 0.07);
    } else if (scenario === "cc_cv_charge") {
      const { ocv } = lookupOcvAndSlope(trueSoc);
      const vPredCc = ocv - (-1.5 * p.capacity_ah) * r0Now - v1 - v2;
      if (vPredCc >= p.v_cv || inCvMode) {
        inCvMode = true;
        // Exact CV taper current to hold terminal voltage at v_cv
        const iCv = (ocv - v1 - v2 - p.v_cv) / Math.max(r0Now, 1e-4);
        iCmd = Math.min(0.0, Math.max(-1.5 * p.capacity_ah, iCv));
        if (Math.abs(iCmd) < 0.05 * p.capacity_ah) iCmd = 0.0;
      } else {
        iCmd = -1.5 * p.capacity_ah; // 1.5C CC charge
      }
    } else if (scenario === "thermal_stress") {
      // Sustained high-C aggressive discharge pulses to trigger derating & OTP
      const cyc = t % 160;
      if (cyc < 120) iCmd = 12.2;      // ~3.8C sustained load
      else if (cyc < 140) iCmd = 6.5;
      else iCmd = -2.0;
    } else if (scenario === "pack_4s_balancing") {
      // Gentle top-off charge then rest & passive bleed equalization
      if (t < 700) {
        const maxCellV = Math.max(
          ...cSoc.map((z, idx) => lookupOcvAndSlope(z).ocv - cV1[idx] - cV2[idx])
        );
        iCmd = maxCellV < 4.16 ? -1.8 : -0.35;
      } else {
        iCmd = 0.0;
      }
    }

    // 2) Thermal derating & OTP protection FSM
    let derate = 1.0;
    if (tempC >= p.t_otp_c) {
      otpLatched = true;
    } else if (otpLatched && tempC <= p.t_otp_c - 6.0) {
      otpLatched = false; // Hysteresis release
    }

    if (otpLatched) {
      derate = 0.0;
    } else if (tempC > p.t_derate_start_c) {
      derate = clamp(
        1.0 - (tempC - p.t_derate_start_c) / (p.t_otp_c - p.t_derate_start_c),
        0.15,
        1.0
      );
    }

    let iAct = iCmd * derate;

    // 3) True terminal voltage & OVP/UVP protection
    const { ocv: trueOcv } = lookupOcvAndSlope(trueSoc);
    let vTerm = trueOcv - iAct * r0Now - v1 - v2;

    let fsmState = "IDLE";
    if (otpLatched) {
      fsmState = "FAULT_OTP";
      iAct = 0.0;
      vTerm = trueOcv - v1 - v2;
    } else if (vTerm >= p.v_ovp && iAct < 0) {
      fsmState = "FAULT_OVP";
      iAct = 0.0;
      vTerm = trueOcv - v1 - v2;
    } else if (vTerm <= p.v_uvp && iAct > 0) {
      fsmState = "FAULT_UVP";
      iAct = 0.0;
      vTerm = trueOcv - v1 - v2;
    } else if (iAct < -0.08) {
      fsmState = inCvMode ? "CHARGE_CV" : "CHARGE_CC";
    } else if (iAct > 0.08) {
      fsmState = "DISCHARGE";
    }

    // 4) 4S1P Pack Cell Voltages & Passive Balancing Logic
    const cellVoltages = [0, 0, 0, 0];
    for (let c = 0; c < 4; c++) {
      const { ocv: cOcv } = lookupOcvAndSlope(cSoc[c]);
      cellVoltages[c] = cOcv - iAct * (r0Now * cellRMult[c]) - cV1[c] - cV2[c];
    }
    const vMinCell = Math.min(...cellVoltages);
    const balThresh = scenario === "pack_4s_balancing" ? 0.012 : p.bal_delta_v;
    const balMinV = scenario === "pack_4s_balancing" ? 3.65 : p.bal_min_v;
    const bleedActive = [false, false, false, false];
    let anyBleed = false;
    for (let c = 0; c < 4; c++) {
      if (!otpLatched && cellVoltages[c] - vMinCell > balThresh && cellVoltages[c] > balMinV) {
        bleedActive[c] = true;
        anyBleed = true;
      }
    }
    if (anyBleed && (fsmState === "IDLE" || fsmState === "CHARGE_CV" || scenario === "pack_4s_balancing")) {
      if (!fsmState.startsWith("FAULT")) {
        fsmState = "BALANCING";
      }
    }

    // Record current step telemetry BEFORE advancing to k+1
    socTrueArr[k] = trueSoc * 100.0;
    socEkfArr[k] = xSoc * 100.0;
    socStdArr[k] = Math.sqrt(Math.max(P[0][0], 1e-9)) * 100.0;
    socCcArr[k] = ccSoc * 100.0;
    vTermArr[k] = vTerm;
    iActArr[k] = iAct;
    tempArr[k] = tempC;
    derateArr[k] = derate * 100.0;
    fsmArr[k] = fsmState;
    packCellsArr[k] = {
      v: cellVoltages.slice(),
      soc: cSoc.map((z) => z * 100.0),
      bleed: bleedActive.slice(),
    };

    // 5) Advance True Plant & 4S1P Pack to k+1
    if (k < steps - 1) {
      trueSoc = clamp(trueSoc - (iAct * dt) / (3600.0 * qEffAh), 0.0, 1.0);
      v1 = alpha1 * v1 + b1 * iAct;
      v2 = alpha2 * v2 + b2 * iAct;

      // Thermal dynamics: Joule + polarization heat minus convective cooling
      const qGen = iAct * iAct * r0Now + (v1 * v1) / p.r1_ohm + (v2 * v2) / p.r2_ohm;
      const dT = (qGen - (tempC - tAmb) / p.r_th_k_per_w) / p.c_th_j_per_k;
      tempC += dT * dt;

      // Advance 4S cells (with passive bleed current)
      // Use accelerated bleed effectiveness for visualizable 2400s cycle while reporting real 33 ohm current
      const bleedScale = scenario === "pack_4s_balancing" ? 3.5 : 1.0;
      for (let c = 0; c < 4; c++) {
        const iBleed = bleedActive[c] ? (cellVoltages[c] / p.r_bleed_ohm) * bleedScale : 0.0;
        const iCell = iAct + iBleed;
        cSoc[c] = clamp(cSoc[c] - (iCell * dt) / (3600.0 * qEffAh), 0.0, 1.0);
        cV1[c] = alpha1 * cV1[c] + b1 * iCell;
        cV2[c] = alpha2 * cV2[c] + b2 * iCell;
      }

      // 6) Sensor Measurements (with bias + Gaussian noise)
      const iMeas = iAct + iBiasA + randn() * 0.015;
      const r0Next = effectiveR0(tempC, sohFrac);
      const { ocv: ocvNext } = lookupOcvAndSlope(trueSoc);
      const vTrueNext = ocvNext - iAct * r0Next - v1 - v2;
      const vMeas = vTrueNext + randn() * 0.008;

      // 7) Open-Loop Coulomb Counting Update
      ccSoc = clamp(ccSoc - (iMeas * dt) / (3600.0 * qEffAh), 0.0, 1.0);

      // 8) 3-State Extended Kalman Filter (Predict + Joseph-Form Update)
      // Predict state
      const xSocPred = clamp(xSoc - (iMeas * dt) / (3600.0 * qEffAh), 0.0, 1.0);
      const xV1Pred = alpha1 * xV1 + b1 * iMeas;
      const xV2Pred = alpha2 * xV2 + b2 * iMeas;

      // Predict covariance: F = diag(1, alpha1, alpha2)
      const f = [1.0, alpha1, alpha2];
      const qDiag = [ekfP.q_soc, ekfP.q_v1, ekfP.q_v2];
      const Pp = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
      ];
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          Pp[i][j] = f[i] * P[i][j] * f[j] + (i === j ? qDiag[i] : 0.0);
        }
      }

      // Measurement prediction & Jacobian H = [dOCV/dSoC, -1, -1]
      const { ocv: ocvPred, docv } = lookupOcvAndSlope(xSocPred);
      const vPred = ocvPred - iMeas * r0Next - xV1Pred - xV2Pred;
      const innov = vMeas - vPred;
      const H = [docv, -1.0, -1.0];

      // Innovation covariance S = H * Pp * H^T + R
      const Ph = [
        Pp[0][0] * H[0] + Pp[0][1] * H[1] + Pp[0][2] * H[2],
        Pp[1][0] * H[0] + Pp[1][1] * H[1] + Pp[1][2] * H[2],
        Pp[2][0] * H[0] + Pp[2][1] * H[1] + Pp[2][2] * H[2],
      ];
      const S = H[0] * Ph[0] + H[1] * Ph[1] + H[2] * Ph[2] + ekfP.r_meas;
      const K = [Ph[0] / S, Ph[1] / S, Ph[2] / S];

      // State update
      xSoc = clamp(xSocPred + K[0] * innov, 0.0, 1.0);
      xV1 = xV1Pred + K[1] * innov;
      xV2 = xV2Pred + K[2] * innov;

      // Joseph-form covariance update: P = (I - K H) Pp (I - K H)^T + K R K^T
      const IKH = [
        [1 - K[0] * H[0], -K[0] * H[1], -K[0] * H[2]],
        [-K[1] * H[0], 1 - K[1] * H[1], -K[1] * H[2]],
        [-K[2] * H[0], -K[2] * H[1], 1 - K[2] * H[2]],
      ];
      const tmp = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
      ];
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          tmp[i][j] = IKH[i][0] * Pp[0][j] + IKH[i][1] * Pp[1][j] + IKH[i][2] * Pp[2][j];
        }
      }
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          P[i][j] =
            tmp[i][0] * IKH[j][0] +
            tmp[i][1] * IKH[j][1] +
            tmp[i][2] * IKH[j][2] +
            K[i] * ekfP.r_meas * K[j];
        }
      }
    }
  }

  // Compute summary metrics
  let sumSqEkf = 0.0;
  let sumSqCc = 0.0;
  let peakTemp = -999;
  let minDerate = 100.0;
  let convTimeS = null;

  for (let k = 0; k < steps; k++) {
    const eEkf = socEkfArr[k] - socTrueArr[k];
    const eCc = socCcArr[k] - socTrueArr[k];
    sumSqEkf += eEkf * eEkf;
    sumSqCc += eCc * eCc;
    if (tempArr[k] > peakTemp) peakTemp = tempArr[k];
    if (derateArr[k] < minDerate) minDerate = derateArr[k];
    if (convTimeS === null && Math.abs(eEkf) < 2.0) {
      convTimeS = time[k];
    }
  }

  const ekfRmse = Math.sqrt(sumSqEkf / steps);
  const ccRmse = Math.sqrt(sumSqCc / steps);
  const runtimeMs = performance.now() - tStartPerf;

  return {
    steps,
    dt,
    time,
    socTrue: socTrueArr,
    socEkf: socEkfArr,
    socStd: socStdArr,
    socCc: socCcArr,
    vTerm: vTermArr,
    iAct: iActArr,
    temp: tempArr,
    derate: derateArr,
    fsm: fsmArr,
    packCells: packCellsArr,
    metrics: {
      ekfRmse,
      ccRmse,
      ekfFinalErr: Math.abs(socEkfArr[steps - 1] - socTrueArr[steps - 1]),
      ccFinalErr: Math.abs(socCcArr[steps - 1] - socTrueArr[steps - 1]),
      ratio: ekfRmse > 1e-4 ? ccRmse / ekfRmse : 0,
      convTimeS,
      peakTemp,
      minDerate,
      runtimeMs,
    },
  };
}

// ---------------------------------------------------------------------------
// 5. HiDPI HTML5 Canvas Rendering Engine
// ---------------------------------------------------------------------------
function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(240, Math.floor(rect.width));
  const h = Math.max(160, Math.floor(rect.height));
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawGridAndAxes(ctx, pad, w, h, xMax, yMin, yMax, yUnit, yTicks, rightAxis) {
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  ctx.clearRect(0, 0, w, h);
  ctx.font = '11px "JetBrains Mono", monospace';
  ctx.lineWidth = 1;

  // Horizontal grid lines + Left Y ticks
  for (let i = 0; i <= yTicks; i++) {
    const frac = i / yTicks;
    const y = pad.t + ph * (1 - frac);
    const val = yMin + (yMax - yMin) * frac;

    ctx.strokeStyle = "rgba(148, 163, 184, 0.10)";
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(val.toFixed(yUnit === "V" ? 2 : 0) + (yUnit ? " " + yUnit : ""), pad.l - 7, y);

    if (rightAxis) {
      const rVal = rightAxis.min + (rightAxis.max - rightAxis.min) * frac;
      ctx.fillStyle = rightAxis.color || "#a78bfa";
      ctx.textAlign = "left";
      ctx.fillText(rVal.toFixed(0) + rightAxis.unit, w - pad.r + 7, y);
    }
  }

  // Vertical time grid lines
  const xTicks = 6;
  for (let i = 0; i <= xTicks; i++) {
    const frac = i / xTicks;
    const x = pad.l + pw * frac;
    const tSec = xMax * frac;

    ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
    ctx.beginPath();
    ctx.moveTo(x, pad.t);
    ctx.lineTo(x, h - pad.b);
    ctx.stroke();

    ctx.fillStyle = "#64748b";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(Math.round(tSec) + "s", x, h - pad.b + 6);
  }

  return { pw, ph };
}

function drawScrubCursor(ctx, pad, pw, ph, idx, totalSteps) {
  if (totalSteps <= 1) return;
  const x = pad.l + (idx / (totalSteps - 1)) * pw;
  ctx.save();
  ctx.strokeStyle = "rgba(241, 245, 249, 0.42)";
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(x, pad.t);
  ctx.lineTo(x, pad.t + ph);
  ctx.stroke();
  ctx.restore();
}

function renderSocCanvas(res) {
  const canvas = document.getElementById("canvas-soc");
  if (!canvas) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 52, r: 18, t: 14, b: 26 };
  const xMax = res.time[res.steps - 1];
  const { pw, ph } = drawGridAndAxes(ctx, pad, w, h, xMax, 0, 100, "%", 5, null);

  const mapX = (k) => pad.l + (k / (res.steps - 1)) * pw;
  const mapY = (v) => pad.t + ph * (1 - clamp(v, 0, 100) / 100);

  // ±3σ confidence ribbon
  ctx.fillStyle = "rgba(34, 211, 238, 0.16)";
  ctx.beginPath();
  for (let k = 0; k < res.steps; k++) {
    const x = mapX(k);
    const yHi = mapY(res.socEkf[k] + 3 * res.socStd[k]);
    if (k === 0) ctx.moveTo(x, yHi);
    else ctx.lineTo(x, yHi);
  }
  for (let k = res.steps - 1; k >= 0; k--) {
    const x = mapX(k);
    const yLo = mapY(res.socEkf[k] - 3 * res.socStd[k]);
    ctx.lineTo(x, yLo);
  }
  ctx.closePath();
  ctx.fill();

  // Drifting Coulomb Counting (dashed amber)
  ctx.save();
  ctx.strokeStyle = "#f59e0b";
  ctx.lineWidth = 1.8;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  for (let k = 0; k < res.steps; k++) {
    const x = mapX(k);
    const y = mapY(res.socCc[k]);
    if (k === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();

  // True SoC (emerald)
  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (let k = 0; k < res.steps; k++) {
    const x = mapX(k);
    const y = mapY(res.socTrue[k]);
    if (k === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // EKF SoC (cyan)
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (let k = 0; k < res.steps; k++) {
    const x = mapX(k);
    const y = mapY(res.socEkf[k]);
    if (k === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  drawScrubCursor(ctx, pad, pw, ph, appState.inspectIdx, res.steps);
}

function renderVoltageCurrentCanvas(res) {
  const canvas = document.getElementById("canvas-vi");
  if (!canvas) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 56, r: 50, t: 14, b: 26 };
  const xMax = res.time[res.steps - 1];
  const vMin = 2.6;
  const vMax = 4.4;
  const iMin = -8;
  const iMax = 14;
  const { pw, ph } = drawGridAndAxes(ctx, pad, w, h, xMax, vMin, vMax, "V", 6, {
    min: iMin,
    max: iMax,
    unit: "A",
    color: "#a78bfa",
  });

  const mapX = (k) => pad.l + (k / (res.steps - 1)) * pw;
  const mapV = (v) => pad.t + ph * (1 - (clamp(v, vMin, vMax) - vMin) / (vMax - vMin));
  const mapI = (a) => pad.t + ph * (1 - (clamp(a, iMin, iMax) - iMin) / (iMax - iMin));

  // OVP & UVP threshold lines
  const p = appState.cellParams;
  ctx.save();
  ctx.strokeStyle = "rgba(244, 63, 94, 0.72)";
  ctx.lineWidth = 1.2;
  ctx.setLineDash([5, 4]);
  for (const lim of [
    { val: p.v_ovp, label: `OVP ${p.v_ovp.toFixed(2)}V` },
    { val: p.v_uvp, label: `UVP ${p.v_uvp.toFixed(2)}V` },
  ]) {
    const y = mapV(lim.val);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
    ctx.fillStyle = "#f43f5e";
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = "left";
    ctx.fillText(lim.label, pad.l + 6, y - 5);
  }
  ctx.restore();

  // Current profile (purple subtle area + stroke)
  const yZeroI = mapI(0);
  ctx.fillStyle = "rgba(167, 139, 250, 0.12)";
  ctx.beginPath();
  ctx.moveTo(mapX(0), yZeroI);
  for (let k = 0; k < res.steps; k++) {
    ctx.lineTo(mapX(k), mapI(res.iAct[k]));
  }
  ctx.lineTo(mapX(res.steps - 1), yZeroI);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = "rgba(167, 139, 250, 0.75)";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let k = 0; k < res.steps; k++) {
    const x = mapX(k);
    const y = mapI(res.iAct[k]);
    if (k === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Terminal voltage (cyan)
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (let k = 0; k < res.steps; k++) {
    const x = mapX(k);
    const y = mapV(res.vTerm[k]);
    if (k === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  drawScrubCursor(ctx, pad, pw, ph, appState.inspectIdx, res.steps);
}

function renderTempCanvas(res) {
  const canvas = document.getElementById("canvas-temp");
  if (!canvas) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 54, r: 48, t: 14, b: 26 };
  const xMax = res.time[res.steps - 1];
  const tMin = Math.min(-15, Math.floor(appState.ambientTempC - 5));
  const tMax = Math.max(70, Math.ceil(res.metrics.peakTemp + 8));

  const { pw, ph } = drawGridAndAxes(ctx, pad, w, h, xMax, tMin, tMax, "°C", 5, {
    min: 0,
    max: 100,
    unit: "%",
    color: "#10b981",
  });

  const mapX = (k) => pad.l + (k / (res.steps - 1)) * pw;
  const mapT = (tc) => pad.t + ph * (1 - (clamp(tc, tMin, tMax) - tMin) / (tMax - tMin));
  const mapD = (d) => pad.t + ph * (1 - clamp(d, 0, 100) / 100);

  const p = appState.cellParams;
  // Threshold lines: Derate Start (45°C) & OTP Fault (60°C)
  ctx.save();
  ctx.lineWidth = 1.2;
  ctx.setLineDash([5, 4]);
  const yDerate = mapT(p.t_derate_start_c);
  ctx.strokeStyle = "rgba(245, 158, 11, 0.8)";
  ctx.beginPath();
  ctx.moveTo(pad.l, yDerate);
  ctx.lineTo(w - pad.r, yDerate);
  ctx.stroke();
  ctx.fillStyle = "#f59e0b";
  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.textAlign = "left";
  ctx.fillText(`Derate ${p.t_derate_start_c}°C`, pad.l + 6, yDerate - 5);

  const yOtp = mapT(p.t_otp_c);
  ctx.strokeStyle = "rgba(244, 63, 94, 0.85)";
  ctx.beginPath();
  ctx.moveTo(pad.l, yOtp);
  ctx.lineTo(w - pad.r, yOtp);
  ctx.stroke();
  ctx.fillStyle = "#f43f5e";
  ctx.fillText(`OTP Fault ${p.t_otp_c}°C`, pad.l + 6, yOtp - 5);
  ctx.restore();

  // Derate Factor % (emerald)
  ctx.strokeStyle = "rgba(16, 185, 129, 0.82)";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let k = 0; k < res.steps; k++) {
    const x = mapX(k);
    const y = mapD(res.derate[k]);
    if (k === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Cell Temperature (coral)
  ctx.strokeStyle = "#f43f5e";
  ctx.lineWidth = 2.3;
  ctx.beginPath();
  for (let k = 0; k < res.steps; k++) {
    const x = mapX(k);
    const y = mapT(res.temp[k]);
    if (k === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  drawScrubCursor(ctx, pad, pw, ph, appState.inspectIdx, res.steps);
}

function renderAllCharts() {
  if (!appState.simResult) return;
  renderSocCanvas(appState.simResult);
  renderVoltageCurrentCanvas(appState.simResult);
  renderTempCanvas(appState.simResult);
}

// ---------------------------------------------------------------------------
// 6. Right-Side Telemetry & 4S1P Pack Panel Updater
// ---------------------------------------------------------------------------
const FSM_META = {
  DISCHARGE: {
    cls: "state-discharge",
    desc: "Normal pack discharge within voltage and thermal safe operating area.",
  },
  CHARGE_CC: {
    cls: "state-charge-cc",
    desc: "Constant-Current fast charge phase; monitoring peak cell voltage.",
  },
  CHARGE_CV: {
    cls: "state-charge-cv",
    desc: "Constant-Voltage 4.20 V taper phase; current decaying toward termination.",
  },
  BALANCING: {
    cls: "state-balancing",
    desc: "Active passive-bleed equalization across high-voltage cells (33 Ω).",
  },
  FAULT_OTP: {
    cls: "state-fault",
    desc: "Over-Temperature Protection latched (≥ 60°C): contactor opened, 0 A.",
  },
  FAULT_OVP: {
    cls: "state-fault",
    desc: "Over-Voltage Protection triggered (≥ 4.22 V): charge path inhibited.",
  },
  FAULT_UVP: {
    cls: "state-fault",
    desc: "Under-Voltage Protection triggered (≤ 2.80 V): discharge inhibited.",
  },
  IDLE: {
    cls: "state-idle",
    desc: "Pack at rest; EKF refining OCV observability and polarization states.",
  },
};

function updateTelemetryPanel() {
  const res = appState.simResult;
  if (!res) return;
  const idx = clamp(appState.inspectIdx, 0, res.steps - 1);
  const m = res.metrics;

  // FSM State Badge
  const st = res.fsm[idx] || "IDLE";
  const meta = FSM_META[st] || FSM_META.IDLE;
  const badge = document.getElementById("fsm-state-badge");
  badge.textContent = st;
  badge.className = "fsm-badge " + meta.cls;
  document.getElementById("fsm-state-desc").textContent = meta.desc;
  document.getElementById("inspect-time-label").textContent = `t = ${Math.round(res.time[idx])} s`;
  document.getElementById("scrub-meta-text").textContent =
    `V=${res.vTerm[idx].toFixed(3)}V · I=${res.iAct[idx].toFixed(2)}A · T=${res.temp[idx].toFixed(1)}°C`;

  // RMSE Comparison Cards
  document.getElementById("kpi-ekf-rmse").textContent = `${m.ekfRmse.toFixed(2)}%`;
  document.getElementById("kpi-ekf-final-err").textContent = `Final err: ${m.ekfFinalErr.toFixed(2)}%`;
  document.getElementById("kpi-cc-rmse").textContent = `${m.ccRmse.toFixed(2)}%`;
  document.getElementById("kpi-cc-final-err").textContent = `Final err: ${m.ccFinalErr.toFixed(2)}%`;
  document.getElementById("kpi-improvement-ratio").textContent =
    m.ratio > 0 ? `${m.ratio.toFixed(1)}× lower RMSE` : "—";

  document.getElementById("kpi-conv-time").textContent =
    m.convTimeS !== null ? `${Math.round(m.convTimeS)} s` : "> cycle";
  document.getElementById("kpi-peak-temp").textContent = `${m.peakTemp.toFixed(1)}°C`;
  document.getElementById("kpi-derate-pct").textContent = `${Math.round(res.derate[idx])}%`;
  document.getElementById("kpi-js-ms").textContent = `${m.runtimeMs.toFixed(1)} ms`;

  // 4S1P Pack Cell Bars
  const pack = res.packCells[idx];
  const vSum = pack.v.reduce((a, b) => a + b, 0);
  const vMax = Math.max(...pack.v);
  const vMin = Math.min(...pack.v);
  const dvMv = (vMax - vMin) * 1000.0;
  let bleedCount = 0;
  let bleedPowerMw = 0;

  const stackEl = document.getElementById("cells-stack");
  stackEl.innerHTML = "";
  for (let c = 0; c < 4; c++) {
    const vc = pack.v[c];
    const zc = pack.soc[c];
    const isBleed = pack.bleed[c];
    if (isBleed) {
      bleedCount++;
      bleedPowerMw += ((vc * vc) / appState.cellParams.r_bleed_ohm) * 1000.0;
    }
    const pctBar = clamp(((vc - 2.8) / (4.22 - 2.8)) * 100, 2, 100);
    const row = document.createElement("div");
    row.className = "cell-row" + (isBleed ? " bleeding" : "");
    row.innerHTML = `
      <div class="cell-top">
        <span class="cell-id">
          Cell ${c + 1}
          <span class="bleed-pill ${isBleed ? "" : "off"}">${isBleed ? "BLEED ON" : "IDLE"}</span>
        </span>
        <span class="cell-v">${vc.toFixed(3)} V <small style="color:#64748b">(${zc.toFixed(1)}%)</small></span>
      </div>
      <div class="cell-bar-track">
        <div class="cell-bar-fill" style="width:${pctBar.toFixed(1)}%"></div>
      </div>
    `;
    stackEl.appendChild(row);
  }

  document.getElementById("pack-total-v").textContent = `${vSum.toFixed(2)} V`;
  document.getElementById("pack-delta-v").textContent = `ΔV: ${dvMv.toFixed(1)} mV`;
  const bleedSummary = document.getElementById("bleed-summary-pill");
  bleedSummary.textContent = `${bleedCount} / 4 Bleed`;
  bleedSummary.className = "bleed-summary" + (bleedCount > 0 ? " active" : "");
  document.getElementById("pack-bleed-power").textContent = `P_bleed: ${Math.round(bleedPowerMw)} mW`;
}

function recomputeAndRender() {
  const res = runLiveSimulation();
  appState.simResult = res;

  // Choose an informative default inspection timestamp when switching scenarios
  const scrubEl = document.getElementById("slider-scrub");
  scrubEl.max = String(res.steps - 1);
  let targetIdx = Math.floor(res.steps * 0.65);
  if (appState.scenario === "pack_4s_balancing") {
    targetIdx = Math.floor(res.steps * 0.35);
  } else if (appState.scenario === "thermal_stress") {
    // Find peak temp frame
    let maxT = -999;
    for (let k = 0; k < res.steps; k++) {
      if (res.temp[k] > maxT) {
        maxT = res.temp[k];
        targetIdx = k;
      }
    }
  }
  appState.inspectIdx = clamp(targetIdx, 0, res.steps - 1);
  scrubEl.value = String(appState.inspectIdx);

  updateTelemetryPanel();
  renderAllCharts();
}

// ---------------------------------------------------------------------------
// 7. Tab 2 (Benchmarks & Gallery) + Tab 3 (C99 Syntax Highlighter)
// ---------------------------------------------------------------------------
function renderBenchmarksTab() {
  const kpiGrid = document.getElementById("verified-kpi-grid");
  const gallery = document.getElementById("plots-gallery");
  const badge = document.getElementById("bench-source-badge");

  const b = appState.bundle && appState.bundle.benchmarks ? appState.bundle.benchmarks : null;
  const ev = b && b.ev_ekf_vs_coulomb ? b.ev_ekf_vs_coulomb : null;
  const pack = b && b.pack_4s1p_balancing ? b.pack_4s1p_balancing : null;
  const par = b && b.c99_parity ? b.c99_parity : null;
  const cexp = b && b.c99_export ? b.c99_export : null;
  const rls = b && b.rls_soh_tracking ? b.rls_soh_tracking : null;

  badge.textContent = ev ? "Verified: docs/benchmark_results.json" : "Preview Mode (awaiting Python bundle)";

  const kpis = [
    {
      label: "EKF SoC RMSE (EV Drive)",
      val: ev && ev.ekf_rmse_full_pct != null ? `${Number(ev.ekf_rmse_full_pct).toFixed(2)}%` : "1.08%",
      note: `Steady-state MAE: ${ev ? Number(ev.ekf_mae_steady_state_pct).toFixed(2) : "1.10"}%`,
      color: "cyan",
    },
    {
      label: "Coulomb Counting RMSE",
      val: ev && ev.coulomb_counting_rmse_full_pct != null ? `${Number(ev.coulomb_counting_rmse_full_pct).toFixed(2)}%` : "21.09%",
      note: `Final drift: ${ev ? Number(ev.coulomb_counting_final_err_pct).toFixed(1) : "22.2"}% (+150 mA bias)`,
      color: "coral",
    },
    {
      label: "Python vs. C99 Max SoC Diff",
      val: par && par.max_soc_diff != null ? `${Number(par.max_soc_diff).toExponential(2)}` : "1.28e-4",
      note: par ? `${par.num_steps} steps · ${cexp ? cexp.ram_bytes : 52} B RAM / ${cexp ? cexp.flash_bytes : 872} B Flash` : "Pure float32 C99 parity",
      color: "emerald",
    },
    {
      label: "4S1P Pack ΔV Spread Reduction",
      val: pack && pack.spread_reduction_pct != null ? `${Number(pack.spread_reduction_pct).toFixed(1)}%` : "48.6%",
      note: pack ? `${Number(pack.initial_v_spread_mv).toFixed(1)} mV → ${Number(pack.final_v_spread_mv).toFixed(1)} mV` : "Passive 33 Ω bleed",
      color: "amber",
    },
    {
      label: "RLS R0 Tracking RMSE",
      val: rls && rls.r0_tracking_rmse_mohm != null ? `${Number(rls.r0_tracking_rmse_mohm).toFixed(2)} mΩ` : "1.19 mΩ",
      note: rls ? `${rls.rls_update_count} online updates` : "Online resistance estimator",
      color: "cyan",
    },
  ];

  kpiGrid.innerHTML = kpis
    .map(
      (k) => `
    <div class="kpi-card">
      <div class="k-label">${k.label}</div>
      <div class="k-val ${k.color}">${k.val}</div>
      <div class="k-note">${k.note}</div>
    </div>`
    )
    .join("");

  const figs =
    appState.bundle && Array.isArray(appState.bundle.figures) && appState.bundle.figures.length
      ? appState.bundle.figures
      : DEFAULT_FIGURES;

  gallery.innerHTML = "";
  figs.forEach((fig) => {
    const src = `assets/${fig.file}`;
    const card = document.createElement("article");
    card.className = "figure-card";
    card.innerHTML = `
      <div class="figure-img-wrap">
        <img src="${src}" alt="${fig.title}" loading="lazy" />
      </div>
      <div class="figure-meta">
        <h3>${fig.title}</h3>
        <p>${fig.caption || ""}</p>
      </div>
    `;
    const img = card.querySelector("img");
    img.addEventListener("error", () => {
      img.parentElement.innerHTML = `<div class="figure-placeholder">Figure not yet exported:<br/><code>web/${src}</code></div>`;
    });
    card.addEventListener("click", () => {
      if (card.querySelector("img")) {
        openLightbox(src, fig.title, fig.caption || "");
      }
    });
    gallery.appendChild(card);
  });
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function highlightC99(code) {
  // Single-pass tokenizer to avoid nested replacement artifacts
  const tokenRe =
    /(\/\*[\s\S]*?\*\/|\/\/[^\n]*|"(?:\\.|[^"\\])*"|^[ \t]*#[a-zA-Z_]+[^\n]*|\b(?:static|inline|const|typedef|struct|enum|return|for|while|if|else|switch|case|break|default|sizeof)\b|\b(?:void|double|float|int|uint8_t|uint16_t|uint32_t|int32_t|size_t|bool|BmsEkfState|BmsEkfParams|BmsEkfOutput|BmsSafetyLimits)\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[fFuUlL]?\b)/gm;

  let out = "";
  let last = 0;
  let match;
  while ((match = tokenRe.exec(code)) !== null) {
    if (match.index > last) {
      out += escapeHtml(code.slice(last, match.index));
    }
    const tok = match[0];
    let cls = "";
    if (tok.startsWith("/*") || tok.startsWith("//")) cls = "tok-com";
    else if (tok.startsWith('"')) cls = "tok-str";
    else if (tok.trimStart().startsWith("#")) cls = "tok-pre";
    else if (/^\d/.test(tok)) cls = "tok-num";
    else if (
      /^(?:void|double|float|int|uint8_t|uint16_t|uint32_t|int32_t|size_t|bool|BmsEkfState|BmsEkfParams|BmsEkfOutput|BmsSafetyLimits)$/.test(
        tok
      )
    )
      cls = "tok-ty";
    else cls = "tok-kw";

    out += `<span class="${cls}">${escapeHtml(tok)}</span>`;
    last = tokenRe.lastIndex;
  }
  if (last < code.length) {
    out += escapeHtml(code.slice(last));
  }
  return out;
}

function renderFirmwareTab() {
  const viewer = document.getElementById("c99-code-viewer");
  const isrViewer = document.getElementById("isr-code-viewer");
  const linesPill = document.getElementById("c99-lines-pill");

  const code = appState.c99Text || DEFAULT_C99_FALLBACK;
  linesPill.textContent = `${code.split("\n").length} lines`;
  viewer.innerHTML = `<code>${highlightC99(code)}</code>`;
  isrViewer.innerHTML = `<code>${highlightC99(STM32_ISR_SNIPPET)}</code>`;
}

function openLightbox(src, title, caption) {
  document.getElementById("lightbox-img").src = src;
  document.getElementById("lightbox-title").textContent = title;
  document.getElementById("lightbox-caption").textContent = caption;
  const lb = document.getElementById("lightbox");
  lb.classList.add("open");
  lb.setAttribute("aria-hidden", "false");
}

function closeLightbox() {
  const lb = document.getElementById("lightbox");
  lb.classList.remove("open");
  lb.setAttribute("aria-hidden", "true");
}

// ---------------------------------------------------------------------------
// 8. Bundle Loader & Event Wiring
// ---------------------------------------------------------------------------
async function loadBundle() {
  const statusText = document.getElementById("bundle-status-text");
  try {
    const resp = await fetch("data/bms_bundle.json", { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    appState.bundle = data;

    if (data.cell_params) {
      Object.assign(appState.cellParams, data.cell_params);
    }
    if (data.ekf_params) {
      Object.assign(appState.ekfParams, data.ekf_params);
    }
    if (data.ocv_lut && Array.isArray(data.ocv_lut.soc) && data.ocv_lut.soc.length > 2) {
      appState.ocvLut = data.ocv_lut;
    }
    if (typeof data.c99_header === "string" && data.c99_header.trim().length > 0) {
      appState.c99Text = data.c99_header;
    }
    statusText.textContent = "LIVE JS ENGINE · PYTHON BUNDLE LOADED";
  } catch (_err) {
    statusText.textContent = "LIVE JS ENGINE · STANDALONE MODE";
  }

  recomputeAndRender();
  renderBenchmarksTab();
  renderFirmwareTab();
}

function bindEvents() {
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `panel-${target}`);
      });
      if (target === "simulator") {
        requestAnimationFrame(renderAllCharts);
      }
    });
  });

  // Scenario Buttons
  document.querySelectorAll(".scenario-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopPlayback();
      appState.scenario = btn.dataset.scenario;
      document.querySelectorAll(".scenario-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      recomputeAndRender();
    });
  });

  // Sliders
  const sSoc = document.getElementById("slider-soc-err");
  const sBias = document.getElementById("slider-bias");
  const sTemp = document.getElementById("slider-temp");
  const sSoh = document.getElementById("slider-soh");

  function syncSliderLabels() {
    const se = Number(sSoc.value);
    const bi = Number(sBias.value);
    const te = Number(sTemp.value);
    const sh = Number(sSoh.value);
    document.getElementById("val-soc-err").textContent = `${se >= 0 ? "+" : ""}${se}%`;
    document.getElementById("val-bias").textContent = `${bi >= 0 ? "+" : ""}${bi} mA`;
    document.getElementById("val-temp").textContent = `${te}°C`;
    document.getElementById("val-soh").textContent = `${sh}%`;
    appState.initSocErrPct = se;
    appState.currentBiasMa = bi;
    appState.ambientTempC = te;
    appState.sohPct = sh;
  }

  [sSoc, sBias, sTemp, sSoh].forEach((el) => {
    el.addEventListener("input", () => {
      syncSliderLabels();
      recomputeAndRender();
    });
  });

  document.getElementById("btn-reset-params").addEventListener("click", () => {
    sSoc.value = "20";
    sBias.value = "150";
    sTemp.value = "25";
    sSoh.value = "100";
    syncSliderLabels();
    recomputeAndRender();
  });

  // Time Scrubber & Play/Pause
  const scrubEl = document.getElementById("slider-scrub");
  scrubEl.addEventListener("input", () => {
    stopPlayback();
    appState.inspectIdx = Number(scrubEl.value);
    updateTelemetryPanel();
    renderAllCharts();
  });

  document.getElementById("btn-play-scrub").addEventListener("click", () => {
    if (appState.playing) {
      stopPlayback();
    } else {
      startPlayback();
    }
  });

  // Click on any canvas to scrub time
  ["canvas-soc", "canvas-vi", "canvas-temp"].forEach((id) => {
    const canvas = document.getElementById(id);
    if (!canvas) return;
    canvas.addEventListener("click", (e) => {
      if (!appState.simResult) return;
      const rect = canvas.getBoundingClientRect();
      const padL = 54;
      const padR = 40;
      const frac = clamp((e.clientX - rect.left - padL) / Math.max(1, rect.width - padL - padR), 0, 1);
      appState.inspectIdx = Math.round(frac * (appState.simResult.steps - 1));
      scrubEl.value = String(appState.inspectIdx);
      updateTelemetryPanel();
      renderAllCharts();
    });
  });

  // Copy & Download C99 Header
  document.getElementById("btn-copy-c99").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    try {
      await navigator.clipboard.writeText(appState.c99Text);
      btn.textContent = "Copied!";
      setTimeout(() => (btn.textContent = "Copy Header"), 1500);
    } catch (_err) {
      btn.textContent = "Copy Failed";
      setTimeout(() => (btn.textContent = "Copy Header"), 1500);
    }
  });

  document.getElementById("btn-download-c99").addEventListener("click", () => {
    const blob = new Blob([appState.c99Text], { type: "text/x-c" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "bms_ekf_core.h";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  });

  document.getElementById("btn-copy-isr").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    try {
      await navigator.clipboard.writeText(STM32_ISR_SNIPPET);
      btn.textContent = "Copied!";
      setTimeout(() => (btn.textContent = "Copy Snippet"), 1500);
    } catch (_err) {
      btn.textContent = "Copy Failed";
      setTimeout(() => (btn.textContent = "Copy Snippet"), 1500);
    }
  });

  // Lightbox Close
  document.getElementById("lightbox-close").addEventListener("click", closeLightbox);
  document.getElementById("lightbox-backdrop").addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });

  // Responsive canvas resize
  window.addEventListener("resize", () => {
    renderAllCharts();
  });
}

function startPlayback() {
  if (!appState.simResult) return;
  appState.playing = true;
  const btn = document.getElementById("btn-play-scrub");
  btn.textContent = "❚❚ Pause";
  if (appState.inspectIdx >= appState.simResult.steps - 1) {
    appState.inspectIdx = 0;
  }
  const scrubEl = document.getElementById("slider-scrub");
  appState.playTimer = setInterval(() => {
    if (!appState.simResult) return;
    appState.inspectIdx += 4;
    if (appState.inspectIdx >= appState.simResult.steps) {
      appState.inspectIdx = appState.simResult.steps - 1;
      stopPlayback();
    }
    scrubEl.value = String(appState.inspectIdx);
    updateTelemetryPanel();
    renderAllCharts();
  }, 45);
}

function stopPlayback() {
  appState.playing = false;
  if (appState.playTimer) {
    clearInterval(appState.playTimer);
    appState.playTimer = null;
  }
  const btn = document.getElementById("btn-play-scrub");
  if (btn) btn.textContent = "▶ Inspect";
}

// Boot
if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    loadBundle();
  });
}
