"""C99 embedded code generator and GCC parity verifier for the 3-state Battery EKF.

Generates a zero-dependency, static-memory C99 header (``bms_ekf_core.h``) with:
- Piecewise-linear OCV lookup table (const Flash/ROM) and exact per-bin dOCV/dSoC
- Arrhenius temperature scaling for internal resistance R0
- 3-state EKF with Joseph-form covariance update in pure IEEE-754 float32
  (zero implicit double promotions under ``-Wdouble-promotion``)
- BMS OVP / UVP / OCP / OTP / UTP safety fault checker (``bms_check_fault``)
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from bms_twin.ekf import (
    BatteryEKF,
    EKFParams,
    _resolve_docv_fn,
    _resolve_ocv_fn,
    _resolve_r0_fn,
    compute_max_error,
    compute_rmse,
)


def _fmt_f32(val: float) -> str:
    """Format a Python float as an explicit C99 float32 literal with 'f' suffix."""
    s = f"{float(val):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _infer_arrhenius_beta(r0_temp_fn: Callable[[float, float], float]) -> float:
    """Infer Arrhenius beta constant (K) from an r0_at_temp(r0_nom, temp_c) callable."""
    try:
        r25 = float(r0_temp_fn(1.0, 25.0))
        r0 = float(r0_temp_fn(1.0, 0.0))
        if r25 > 0.0 and r0 > 0.0:
            inv_diff = (1.0 / 273.15) - (1.0 / 298.15)
            return float(math.log(r0 / r25) / inv_diff)
    except Exception:
        pass
    return 1800.0


def _format_float_array(values: np.ndarray, indent: str = "    ", per_line: int = 6) -> str:
    tokens = [_fmt_f32(float(v)) for v in values]
    lines: list[str] = []
    for i in range(0, len(tokens), per_line):
        lines.append(indent + ", ".join(tokens[i : i + per_line]))
    return ",\n".join(lines)


def export_bms_c99(
    ekf_params: EKFParams,
    ocv_lut_soc: np.ndarray,
    ocv_lut_v: np.ndarray,
    output_dir: str | Path,
    r0_temp_beta: Optional[float] = None,
) -> dict[str, object]:
    """Export pure C99 static-memory EKF header and verification harness.

    Parameters
    ----------
    ekf_params:
        ``EKFParams`` instance defining cell & filter noise parameters.
    ocv_lut_soc:
        1D monotonically increasing SoC breakpoints in ``[0, 1]`` (e.g. 101 points).
    ocv_lut_v:
        1D OCV voltages (V) corresponding to ``ocv_lut_soc``.
    output_dir:
        Directory where ``bms_ekf_core.h`` and ``verify_ekf_parity.c`` will be written.
    r0_temp_beta:
        Optional Arrhenius beta (K) for ``bms_r0_at_temp``. If omitted, inferred
        from the active ``r0_at_temp`` function (defaults to 1800.0 K).

    Returns
    -------
    dict with keys: ``header_path``, ``harness_path``, ``flash_bytes``, ``ram_bytes``.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    soc_arr = np.asarray(ocv_lut_soc, dtype=np.float64)
    v_arr = np.asarray(ocv_lut_v, dtype=np.float64)
    if soc_arr.ndim != 1 or v_arr.ndim != 1 or len(soc_arr) != len(v_arr) or len(soc_arr) < 2:
        raise ValueError("ocv_lut_soc and ocv_lut_v must be 1D arrays of equal length >= 2.")

    n_lut = len(soc_arr)
    beta = float(r0_temp_beta) if r0_temp_beta is not None else _infer_arrhenius_beta(_resolve_r0_fn())

    cap_ah = float(getattr(ekf_params, "capacity_ah", 3.5))
    r0_nom = float(getattr(ekf_params, "r0_nom", 0.032))
    r1 = float(getattr(ekf_params, "r1", 0.018))
    c1 = float(getattr(ekf_params, "c1", 1800.0))
    r2 = float(getattr(ekf_params, "r2", 0.025))
    c2 = float(getattr(ekf_params, "c2", 12000.0))
    q_soc = float(getattr(ekf_params, "q_soc", 1e-7))
    q_rc1 = float(getattr(ekf_params, "q_rc1", 1e-6))
    q_rc2 = float(getattr(ekf_params, "q_rc2", 1e-6))
    r_meas = float(getattr(ekf_params, "r_meas", 4e-4))

    header_code = f"""/*
 * bms_ekf_core.h — Auto-generated C99 Static-Memory 3-State Battery EKF
 *
 * Features:
 *   - Zero dynamic allocation, zero external dependencies (pure C99 + <math.h>)
 *   - Pure IEEE-754 float32 arithmetic (zero implicit double promotion)
 *   - Piecewise-linear OCV lookup table ({n_lut} points) with exact per-bin dOCV/dSoC
 *   - Joseph-form 3x3 covariance update for guaranteed symmetry & PSD stability
 *   - BMS OVP / UVP / OCP / OTP / UTP safety fault checker
 */

#ifndef BMS_EKF_CORE_H
#define BMS_EKF_CORE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define BMS_OCV_LUT_LEN {n_lut}u
#define BMS_R0_ARRHENIUS_BETA {_fmt_f32(beta)}

/* Fault bitmask flags returned by bms_check_fault() */
#define BMS_FAULT_NONE          0u
#define BMS_FAULT_OVP           (1u << 0)
#define BMS_FAULT_UVP           (1u << 1)
#define BMS_FAULT_OCP_DISCHARGE (1u << 2)
#define BMS_FAULT_OCP_CHARGE    (1u << 3)
#define BMS_FAULT_OTP           (1u << 4)
#define BMS_FAULT_UTP           (1u << 5)

typedef struct {{
    float capacity_ah;
    float r0_nom;
    float r1;
    float c1;
    float r2;
    float c2;
    float q_soc;
    float q_rc1;
    float q_rc2;
    float r_meas;
}} BmsEkfParams;

typedef struct {{
    float x[3];     /* [soc, v_rc1, v_rc2] */
    float P[3][3];  /* 3x3 error covariance matrix */
    float soh;      /* State of Health scaling factor in (0, 1.5] */
}} BmsEkfState;

typedef struct {{
    float soc_est;
    float v_rc1_est;
    float v_rc2_est;
    float v_pred;
    float innovation;
    float soc_std;
}} BmsEkfOutput;

typedef struct {{
    float v_ovp_max;
    float v_uvp_min;
    float i_ocp_discharge_max;
    float i_ocp_charge_min;
    float temp_otp_max;
    float temp_utp_min;
}} BmsSafetyLimits;

static const float BMS_OCV_LUT_SOC[BMS_OCV_LUT_LEN] = {{
{_format_float_array(soc_arr)}
}};

static const float BMS_OCV_LUT_V[BMS_OCV_LUT_LEN] = {{
{_format_float_array(v_arr)}
}};

static const BmsEkfParams BMS_DEFAULT_EKF_PARAMS = {{
    {_fmt_f32(cap_ah)},
    {_fmt_f32(r0_nom)},
    {_fmt_f32(r1)},
    {_fmt_f32(c1)},
    {_fmt_f32(r2)},
    {_fmt_f32(c2)},
    {_fmt_f32(q_soc)},
    {_fmt_f32(q_rc1)},
    {_fmt_f32(q_rc2)},
    {_fmt_f32(r_meas)}
}};

static const BmsSafetyLimits BMS_DEFAULT_SAFETY_LIMITS = {{
    4.25f,   /* v_ovp_max (V) */
    2.80f,   /* v_uvp_min (V) */
    10.0f,   /* i_ocp_discharge_max (A) */
    -5.0f,   /* i_ocp_charge_min (A) */
    60.0f,   /* temp_otp_max (deg C) */
    -10.0f   /* temp_utp_min (deg C) */
}};

static inline float bms_clampf(float val, float lo, float hi) {{
    if (val < lo) {{
        return lo;
    }}
    if (val > hi) {{
        return hi;
    }}
    return val;
}}

static inline float bms_r0_at_temp(float r0_nom, float temp_c) {{
    const float t_clamped = bms_clampf(temp_c, -40.0f, 120.0f);
    const float t_k = t_clamped + 273.15f;
    const float t_ref_k = 298.15f;
    return r0_nom * expf(BMS_R0_ARRHENIUS_BETA * ((1.0f / t_k) - (1.0f / t_ref_k)));
}}

static inline float bms_ocv_lookup(float soc, float *docv_out) {{
    const float z = bms_clampf(
        soc,
        BMS_OCV_LUT_SOC[0],
        BMS_OCV_LUT_SOC[BMS_OCV_LUT_LEN - 1u]
    );

    size_t lo = 0u;
    size_t hi = (size_t)(BMS_OCV_LUT_LEN - 2u);
    while (lo < hi) {{
        size_t mid = lo + ((hi - lo) >> 1u);
        if (z < BMS_OCV_LUT_SOC[mid + 1u]) {{
            hi = mid;
        }} else {{
            lo = mid + 1u;
        }}
    }}

    const float s0 = BMS_OCV_LUT_SOC[lo];
    const float s1 = BMS_OCV_LUT_SOC[lo + 1u];
    const float v0 = BMS_OCV_LUT_V[lo];
    const float v1 = BMS_OCV_LUT_V[lo + 1u];
    const float ds = s1 - s0;
    const float slope = (ds > 1e-9f) ? ((v1 - v0) / ds) : 0.0f;

    if (docv_out != NULL) {{
        *docv_out = slope;
    }}
    return v0 + slope * (z - s0);
}}

static inline void bms_ekf_init(BmsEkfState *state, float soc_init, float soh) {{
    state->x[0] = bms_clampf(soc_init, 0.0f, 1.0f);
    state->x[1] = 0.0f;
    state->x[2] = 0.0f;
    state->soh = bms_clampf(soh, 0.1f, 1.5f);

    for (size_t i = 0u; i < 3u; ++i) {{
        for (size_t j = 0u; j < 3u; ++j) {{
            state->P[i][j] = 0.0f;
        }}
    }}
    state->P[0][0] = 0.05f;
    state->P[1][1] = 1e-4f;
    state->P[2][2] = 1e-4f;
}}

static inline void bms_ekf_step(
    BmsEkfState *state,
    const BmsEkfParams *params,
    float current_a,
    float v_meas,
    float dt,
    float temp_c,
    BmsEkfOutput *out
) {{
    const float q_eff = 3600.0f * params->capacity_ah * state->soh;
    const float tau1 = params->r1 * params->c1;
    const float tau2 = params->r2 * params->c2;
    const float alpha1 = expf(-dt / tau1);
    const float alpha2 = expf(-dt / tau2);

    /* 1. State prediction */
    const float soc_pred = bms_clampf(state->x[0] - (current_a * dt) / q_eff, 0.0f, 1.0f);
    const float v_rc1_pred = alpha1 * state->x[1] + params->r1 * (1.0f - alpha1) * current_a;
    const float v_rc2_pred = alpha2 * state->x[2] + params->r2 * (1.0f - alpha2) * current_a;

    /* 2. Covariance prediction: P_pred = F * P * F^T + Q (F is diagonal) */
    const float f_diag[3] = {{1.0f, alpha1, alpha2}};
    const float q_diag[3] = {{params->q_soc, params->q_rc1, params->q_rc2}};
    float P_pred[3][3];
    for (size_t i = 0u; i < 3u; ++i) {{
        for (size_t j = 0u; j < 3u; ++j) {{
            P_pred[i][j] = f_diag[i] * state->P[i][j] * f_diag[j];
        }}
        P_pred[i][i] += q_diag[i];
    }}

    /* 3. Measurement prediction & Jacobian H = [dOCV/dSoC, -1, -1] */
    float docv = 0.0f;
    const float ocv_pred = bms_ocv_lookup(soc_pred, &docv);
    const float r0 = bms_r0_at_temp(params->r0_nom, temp_c);
    const float v_pred = ocv_pred - current_a * r0 - v_rc1_pred - v_rc2_pred;
    const float innovation = v_meas - v_pred;

    const float H[3] = {{docv, -1.0f, -1.0f}};

    /* 4. Innovation covariance S and Kalman gain K */
    float PHt[3];
    for (size_t i = 0u; i < 3u; ++i) {{
        PHt[i] = P_pred[i][0] * H[0] + P_pred[i][1] * H[1] + P_pred[i][2] * H[2];
    }}
    float S = H[0] * PHt[0] + H[1] * PHt[1] + H[2] * PHt[2] + params->r_meas;
    if (S < 1e-12f) {{
        S = 1e-12f;
    }}

    float K[3];
    const float inv_S = 1.0f / S;
    for (size_t i = 0u; i < 3u; ++i) {{
        K[i] = PHt[i] * inv_S;
    }}

    /* 5. State update */
    state->x[0] = bms_clampf(soc_pred + K[0] * innovation, 0.0f, 1.0f);
    state->x[1] = v_rc1_pred + K[1] * innovation;
    state->x[2] = v_rc2_pred + K[2] * innovation;

    /* 6. Joseph-form covariance update: P = A * P_pred * A^T + R * K * K^T */
    float A[3][3];
    for (size_t i = 0u; i < 3u; ++i) {{
        for (size_t j = 0u; j < 3u; ++j) {{
            const float eye_ij = (i == j) ? 1.0f : 0.0f;
            A[i][j] = eye_ij - K[i] * H[j];
        }}
    }}

    float AP[3][3];
    for (size_t i = 0u; i < 3u; ++i) {{
        for (size_t j = 0u; j < 3u; ++j) {{
            AP[i][j] = A[i][0] * P_pred[0][j] + A[i][1] * P_pred[1][j] + A[i][2] * P_pred[2][j];
        }}
    }}

    float P_upd[3][3];
    for (size_t i = 0u; i < 3u; ++i) {{
        for (size_t j = 0u; j < 3u; ++j) {{
            const float ap_at = AP[i][0] * A[j][0] + AP[i][1] * A[j][1] + AP[i][2] * A[j][2];
            P_upd[i][j] = ap_at + params->r_meas * K[i] * K[j];
        }}
    }}

    /* Symmetrize */
    for (size_t i = 0u; i < 3u; ++i) {{
        for (size_t j = i; j < 3u; ++j) {{
            const float sym = 0.5f * (P_upd[i][j] + P_upd[j][i]);
            state->P[i][j] = sym;
            state->P[j][i] = sym;
        }}
    }}

    if (out != NULL) {{
        const float soc_var = (state->P[0][0] > 0.0f) ? state->P[0][0] : 0.0f;
        out->soc_est = state->x[0];
        out->v_rc1_est = state->x[1];
        out->v_rc2_est = state->x[2];
        out->v_pred = v_pred;
        out->innovation = innovation;
        out->soc_std = sqrtf(soc_var);
    }}
}}

static inline uint32_t bms_check_fault(
    float v_cell,
    float current_a,
    float temp_c,
    const BmsSafetyLimits *limits
) {{
    const BmsSafetyLimits *lim = (limits != NULL) ? limits : &BMS_DEFAULT_SAFETY_LIMITS;
    uint32_t faults = BMS_FAULT_NONE;

    if (v_cell > lim->v_ovp_max) {{
        faults |= BMS_FAULT_OVP;
    }}
    if (v_cell < lim->v_uvp_min) {{
        faults |= BMS_FAULT_UVP;
    }}
    if (current_a > lim->i_ocp_discharge_max) {{
        faults |= BMS_FAULT_OCP_DISCHARGE;
    }}
    if (current_a < lim->i_ocp_charge_min) {{
        faults |= BMS_FAULT_OCP_CHARGE;
    }}
    if (temp_c > lim->temp_otp_max) {{
        faults |= BMS_FAULT_OTP;
    }}
    if (temp_c < lim->temp_utp_min) {{
        faults |= BMS_FAULT_UTP;
    }}

    return faults;
}}

#endif /* BMS_EKF_CORE_H */
"""

    harness_code = """/*
 * verify_ekf_parity.c — Host verification harness for bms_ekf_core.h
 *
 * Usage:
 *   ./verify_ekf_parity [soc_init] [soh]
 *
 * Reads lines of:   current_a v_meas dt temp_c
 * Prints lines of:  soc_est v_pred innovation soc_std
 */

#include <stdio.h>
#include <stdlib.h>

#include "bms_ekf_core.h"

int main(int argc, char **argv) {
    float soc_init = 0.5f;
    float soh = 1.0f;

    if (argc >= 2) {
        soc_init = strtof(argv[1], NULL);
    }
    if (argc >= 3) {
        soh = strtof(argv[2], NULL);
    }

    BmsEkfState state;
    bms_ekf_init(&state, soc_init, soh);

    float current_a = 0.0f;
    float v_meas = 0.0f;
    float dt = 1.0f;
    float temp_c = 25.0f;

    while (scanf("%f %f %f %f", &current_a, &v_meas, &dt, &temp_c) == 4) {
        BmsEkfOutput out;
        bms_ekf_step(&state, &BMS_DEFAULT_EKF_PARAMS, current_a, v_meas, dt, temp_c, &out);
        (void)bms_check_fault(v_meas, current_a, temp_c, &BMS_DEFAULT_SAFETY_LIMITS);
        printf(
            "%.8f %.8f %.8f %.8f\\n",
            (double)out.soc_est,
            (double)out.v_pred,
            (double)out.innovation,
            (double)out.soc_std
        );
    }

    return 0;
}
"""

    header_path = out_path / "bms_ekf_core.h"
    harness_path = out_path / "verify_ekf_parity.c"
    header_path.write_text(header_code, encoding="utf-8")
    harness_path.write_text(harness_code, encoding="utf-8")

    # Static memory footprint (bytes):
    # Flash/ROM: 2 * n_lut floats + BmsEkfParams (10 floats) + BmsSafetyLimits (6 floats)
    flash_bytes = int((2 * n_lut + 10 + 6) * 4)
    # RAM: BmsEkfState = x[3] (12B) + P[3][3] (36B) + soh (4B) = 52B
    ram_bytes = int((3 + 9 + 1) * 4)

    return {
        "header_path": str(header_path),
        "harness_path": str(harness_path),
        "flash_bytes": flash_bytes,
        "ram_bytes": ram_bytes,
    }


def verify_ekf_c99_parity(
    currents: np.ndarray,
    v_meas: np.ndarray,
    dt: float,
    temps: Optional[np.ndarray],
    ekf_params: EKFParams,
    soc_init: float,
    ocv_fn: Optional[Callable[[float], float]],
    docv_fn: Optional[Callable[[float], float]],
    output_dir: str | Path,
    soh: float = 1.0,
    lut_points: int = 101,
) -> dict[str, object]:
    """Export C99 EKF, compile with strict GCC flags, and verify parity against Python EKF.

    Compiles with:
        ``gcc -std=c99 -O2 -Wall -Wextra -Werror -Wdouble-promotion ... -lm``

    Returns
    -------
    dict with keys:
        ``compiled``, ``max_soc_diff``, ``rmse_soc_diff``, ``max_v_pred_diff``, ``num_steps``.
    """
    i_arr = np.asarray(currents, dtype=np.float64)
    v_arr = np.asarray(v_meas, dtype=np.float64)
    n = len(i_arr)
    if temps is None:
        t_arr = np.full(n, 25.0, dtype=np.float64)
    else:
        t_arr = np.asarray(temps, dtype=np.float64)

    resolved_ocv = _resolve_ocv_fn(ocv_fn)
    resolved_docv = _resolve_docv_fn(docv_fn)

    lut_soc = np.linspace(0.0, 1.0, lut_points, dtype=np.float64)
    lut_v = np.array([float(resolved_ocv(float(s))) for s in lut_soc], dtype=np.float64)

    export_info = export_bms_c99(
        ekf_params=ekf_params,
        ocv_lut_soc=lut_soc,
        ocv_lut_v=lut_v,
        output_dir=output_dir,
    )

    out_path = Path(output_dir)
    harness_path = Path(str(export_info["harness_path"]))
    bin_path = out_path / "verify_ekf_parity"

    compile_cmd = [
        "gcc",
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wdouble-promotion",
        str(harness_path),
        "-o",
        str(bin_path),
        "-lm",
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    if comp.returncode != 0:
        raise RuntimeError(
            f"C99 compilation failed (exit {comp.returncode}):\n"
            f"STDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"
        )

    stdin_lines = [
        f"{float(i_arr[k]):.8f} {float(v_arr[k]):.8f} {float(dt):.8f} {float(t_arr[k]):.8f}"
        for k in range(n)
    ]
    stdin_payload = "\n".join(stdin_lines) + "\n"

    run_proc = subprocess.run(
        [str(bin_path), f"{float(soc_init):.8f}", f"{float(soh):.8f}"],
        input=stdin_payload,
        capture_output=True,
        text=True,
        check=True,
    )

    c_soc = np.empty(n, dtype=np.float64)
    c_vpred = np.empty(n, dtype=np.float64)
    out_lines = [line.strip() for line in run_proc.stdout.strip().splitlines() if line.strip()]
    if len(out_lines) != n:
        raise RuntimeError(f"Expected {n} lines from C99 harness, got {len(out_lines)}.")

    for k, line in enumerate(out_lines):
        parts = line.split()
        c_soc[k] = float(parts[0])
        c_vpred[k] = float(parts[1])

    py_ekf = BatteryEKF(
        params=ekf_params,
        soc_init=soc_init,
        soh=soh,
        ocv_fn=resolved_ocv,
        docv_fn=resolved_docv,
    )
    py_trace = py_ekf.run_trace(i_arr, v_arr, dt, t_arr)

    return {
        "compiled": True,
        "max_soc_diff": compute_max_error(py_trace["soc_est"], c_soc),
        "rmse_soc_diff": compute_rmse(py_trace["soc_est"], c_soc),
        "max_v_pred_diff": compute_max_error(py_trace["v_pred"], c_vpred),
        "num_steps": int(n),
    }
