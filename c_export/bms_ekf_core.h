/*
 * bms_ekf_core.h — Auto-generated C99 Static-Memory 3-State Battery EKF
 *
 * Features:
 *   - Zero dynamic allocation, zero external dependencies (pure C99 + <math.h>)
 *   - Pure IEEE-754 float32 arithmetic (zero implicit double promotion)
 *   - Piecewise-linear OCV lookup table (101 points) with exact per-bin dOCV/dSoC
 *   - Joseph-form 3x3 covariance update for guaranteed symmetry & PSD stability
 *   - BMS OVP / UVP / OCP / OTP / UTP safety fault checker
 */

#ifndef BMS_EKF_CORE_H
#define BMS_EKF_CORE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define BMS_OCV_LUT_LEN 101u
#define BMS_R0_ARRHENIUS_BETA 2400.0f

/* Fault bitmask flags returned by bms_check_fault() */
#define BMS_FAULT_NONE          0u
#define BMS_FAULT_OVP           (1u << 0)
#define BMS_FAULT_UVP           (1u << 1)
#define BMS_FAULT_OCP_DISCHARGE (1u << 2)
#define BMS_FAULT_OCP_CHARGE    (1u << 3)
#define BMS_FAULT_OTP           (1u << 4)
#define BMS_FAULT_UTP           (1u << 5)

typedef struct {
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
} BmsEkfParams;

typedef struct {
    float x[3];     /* [soc, v_rc1, v_rc2] */
    float P[3][3];  /* 3x3 error covariance matrix */
    float soh;      /* State of Health scaling factor in (0, 1.5] */
} BmsEkfState;

typedef struct {
    float soc_est;
    float v_rc1_est;
    float v_rc2_est;
    float v_pred;
    float innovation;
    float soc_std;
} BmsEkfOutput;

typedef struct {
    float v_ovp_max;
    float v_uvp_min;
    float i_ocp_discharge_max;
    float i_ocp_charge_min;
    float temp_otp_max;
    float temp_utp_min;
} BmsSafetyLimits;

static const float BMS_OCV_LUT_SOC[BMS_OCV_LUT_LEN] = {
    0.0f, 0.01f, 0.02f, 0.03f, 0.04f, 0.05f,
    0.06f, 0.07f, 0.08f, 0.09f, 0.1f, 0.11f,
    0.12f, 0.13f, 0.14f, 0.15f, 0.16f, 0.17f,
    0.18f, 0.19f, 0.2f, 0.21f, 0.22f, 0.23f,
    0.24f, 0.25f, 0.26f, 0.27f, 0.28f, 0.29f,
    0.3f, 0.31f, 0.32f, 0.33f, 0.34f, 0.35f,
    0.36f, 0.37f, 0.38f, 0.39f, 0.4f, 0.41f,
    0.42f, 0.43f, 0.44f, 0.45f, 0.46f, 0.47f,
    0.48f, 0.49f, 0.5f, 0.51f, 0.52f, 0.53f,
    0.54f, 0.55f, 0.56f, 0.57f, 0.58f, 0.59f,
    0.6f, 0.61f, 0.62f, 0.63f, 0.64f, 0.65f,
    0.66f, 0.67f, 0.68f, 0.69f, 0.7f, 0.71f,
    0.72f, 0.73f, 0.74f, 0.75f, 0.76f, 0.77f,
    0.78f, 0.79f, 0.8f, 0.81f, 0.82f, 0.83f,
    0.84f, 0.85f, 0.86f, 0.87f, 0.88f, 0.89f,
    0.9f, 0.91f, 0.92f, 0.93f, 0.94f, 0.95f,
    0.96f, 0.97f, 0.98f, 0.99f, 1.0f
};

static const float BMS_OCV_LUT_V[BMS_OCV_LUT_LEN] = {
    3.0f, 3.07310586f, 3.13538499f, 3.18862508f, 3.23431926f, 3.27371464f,
    3.30785283f, 3.33760381f, 3.36369418f, 3.38673078f, 3.40722044f, 3.42558645f,
    3.44218227f, 3.45730312f, 3.47119552f, 3.48406529f, 3.49608433f, 3.50739614f,
    3.51812052f, 3.52835749f, 3.53819051f, 3.54768926f, 3.55691187f, 3.56590684f,
    3.57471461f, 3.5833689f, 3.59189783f, 3.60032483f, 3.60866938f, 3.61694773f,
    3.62517337f, 3.63335751f, 3.64150948f, 3.64963697f, 3.65774638f, 3.66584298f,
    3.67393112f, 3.68201436f, 3.69009564f, 3.69817733f, 3.70626137f, 3.7143493f,
    3.72244237f, 3.73054155f, 3.7386476f, 3.74676108f, 3.75488243f, 3.76301191f,
    3.77114973f, 3.77929596f, 3.78745064f, 3.79561371f, 3.80378508f, 3.81196461f,
    3.82015213f, 3.82834743f, 3.83655028f, 3.84476042f, 3.85297758f, 3.86120149f,
    3.86943184f, 3.87766832f, 3.88591063f, 3.89415842f, 3.90241139f, 3.91066918f,
    3.91893147f, 3.92719791f, 3.93546815f, 3.94374185f, 3.95201865f, 3.96029821f,
    3.96858018f, 3.97686419f, 3.9851499f, 3.99343695f, 4.00172498f, 4.01001364f,
    4.01830256f, 4.02659139f, 4.03487978f, 4.04316735f, 4.05145376f, 4.05973865f,
    4.06802165f, 4.07630241f, 4.08458056f, 4.09285576f, 4.10112763f, 4.10939582f,
    4.11765996f, 4.12591971f, 4.13417469f, 4.14242456f, 4.15066894f, 4.15890749f,
    4.16713983f, 4.17536561f, 4.18358447f, 4.19179605f, 4.19999999f
};

static const BmsEkfParams BMS_DEFAULT_EKF_PARAMS = {
    3.5f,
    0.032f,
    0.018f,
    1800.0f,
    0.025f,
    12000.0f,
    2e-06f,
    1e-06f,
    1e-06f,
    2.5e-05f
};

static const BmsSafetyLimits BMS_DEFAULT_SAFETY_LIMITS = {
    4.25f,   /* v_ovp_max (V) */
    2.80f,   /* v_uvp_min (V) */
    10.0f,   /* i_ocp_discharge_max (A) */
    -5.0f,   /* i_ocp_charge_min (A) */
    60.0f,   /* temp_otp_max (deg C) */
    -10.0f   /* temp_utp_min (deg C) */
};

static inline float bms_clampf(float val, float lo, float hi) {
    if (val < lo) {
        return lo;
    }
    if (val > hi) {
        return hi;
    }
    return val;
}

static inline float bms_r0_at_temp(float r0_nom, float temp_c) {
    const float t_k = temp_c + 273.15f;
    const float t_ref_k = 298.15f;
    return r0_nom * expf(BMS_R0_ARRHENIUS_BETA * ((1.0f / t_k) - (1.0f / t_ref_k)));
}

static inline float bms_ocv_lookup(float soc, float *docv_out) {
    const float z = bms_clampf(
        soc,
        BMS_OCV_LUT_SOC[0],
        BMS_OCV_LUT_SOC[BMS_OCV_LUT_LEN - 1u]
    );

    size_t lo = 0u;
    size_t hi = (size_t)(BMS_OCV_LUT_LEN - 2u);
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1u);
        if (z < BMS_OCV_LUT_SOC[mid + 1u]) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }

    const float s0 = BMS_OCV_LUT_SOC[lo];
    const float s1 = BMS_OCV_LUT_SOC[lo + 1u];
    const float v0 = BMS_OCV_LUT_V[lo];
    const float v1 = BMS_OCV_LUT_V[lo + 1u];
    const float ds = s1 - s0;
    const float slope = (ds > 1e-9f) ? ((v1 - v0) / ds) : 0.0f;

    if (docv_out != NULL) {
        *docv_out = slope;
    }
    return v0 + slope * (z - s0);
}

static inline void bms_ekf_init(BmsEkfState *state, float soc_init, float soh) {
    state->x[0] = bms_clampf(soc_init, 0.0f, 1.0f);
    state->x[1] = 0.0f;
    state->x[2] = 0.0f;
    state->soh = bms_clampf(soh, 0.1f, 1.5f);

    for (size_t i = 0u; i < 3u; ++i) {
        for (size_t j = 0u; j < 3u; ++j) {
            state->P[i][j] = 0.0f;
        }
    }
    state->P[0][0] = 0.05f;
    state->P[1][1] = 1e-4f;
    state->P[2][2] = 1e-4f;
}

static inline void bms_ekf_step(
    BmsEkfState *state,
    const BmsEkfParams *params,
    float current_a,
    float v_meas,
    float dt,
    float temp_c,
    BmsEkfOutput *out
) {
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
    const float f_diag[3] = {1.0f, alpha1, alpha2};
    const float q_diag[3] = {params->q_soc, params->q_rc1, params->q_rc2};
    float P_pred[3][3];
    for (size_t i = 0u; i < 3u; ++i) {
        for (size_t j = 0u; j < 3u; ++j) {
            P_pred[i][j] = f_diag[i] * state->P[i][j] * f_diag[j];
        }
        P_pred[i][i] += q_diag[i];
    }

    /* 3. Measurement prediction & Jacobian H = [dOCV/dSoC, -1, -1] */
    float docv = 0.0f;
    const float ocv_pred = bms_ocv_lookup(soc_pred, &docv);
    const float r0 = bms_r0_at_temp(params->r0_nom, temp_c);
    const float v_pred = ocv_pred - current_a * r0 - v_rc1_pred - v_rc2_pred;
    const float innovation = v_meas - v_pred;

    const float H[3] = {docv, -1.0f, -1.0f};

    /* 4. Innovation covariance S and Kalman gain K */
    float PHt[3];
    for (size_t i = 0u; i < 3u; ++i) {
        PHt[i] = P_pred[i][0] * H[0] + P_pred[i][1] * H[1] + P_pred[i][2] * H[2];
    }
    float S = H[0] * PHt[0] + H[1] * PHt[1] + H[2] * PHt[2] + params->r_meas;
    if (S < 1e-12f) {
        S = 1e-12f;
    }

    float K[3];
    const float inv_S = 1.0f / S;
    for (size_t i = 0u; i < 3u; ++i) {
        K[i] = PHt[i] * inv_S;
    }

    /* 5. State update */
    state->x[0] = bms_clampf(soc_pred + K[0] * innovation, 0.0f, 1.0f);
    state->x[1] = v_rc1_pred + K[1] * innovation;
    state->x[2] = v_rc2_pred + K[2] * innovation;

    /* 6. Joseph-form covariance update: P = A * P_pred * A^T + R * K * K^T */
    float A[3][3];
    for (size_t i = 0u; i < 3u; ++i) {
        for (size_t j = 0u; j < 3u; ++j) {
            const float eye_ij = (i == j) ? 1.0f : 0.0f;
            A[i][j] = eye_ij - K[i] * H[j];
        }
    }

    float AP[3][3];
    for (size_t i = 0u; i < 3u; ++i) {
        for (size_t j = 0u; j < 3u; ++j) {
            AP[i][j] = A[i][0] * P_pred[0][j] + A[i][1] * P_pred[1][j] + A[i][2] * P_pred[2][j];
        }
    }

    float P_upd[3][3];
    for (size_t i = 0u; i < 3u; ++i) {
        for (size_t j = 0u; j < 3u; ++j) {
            const float ap_at = AP[i][0] * A[j][0] + AP[i][1] * A[j][1] + AP[i][2] * A[j][2];
            P_upd[i][j] = ap_at + params->r_meas * K[i] * K[j];
        }
    }

    /* Symmetrize */
    for (size_t i = 0u; i < 3u; ++i) {
        for (size_t j = i; j < 3u; ++j) {
            const float sym = 0.5f * (P_upd[i][j] + P_upd[j][i]);
            state->P[i][j] = sym;
            state->P[j][i] = sym;
        }
    }

    if (out != NULL) {
        const float soc_var = (state->P[0][0] > 0.0f) ? state->P[0][0] : 0.0f;
        out->soc_est = state->x[0];
        out->v_rc1_est = state->x[1];
        out->v_rc2_est = state->x[2];
        out->v_pred = v_pred;
        out->innovation = innovation;
        out->soc_std = sqrtf(soc_var);
    }
}

static inline uint32_t bms_check_fault(
    float v_cell,
    float current_a,
    float temp_c,
    const BmsSafetyLimits *limits
) {
    const BmsSafetyLimits *lim = (limits != NULL) ? limits : &BMS_DEFAULT_SAFETY_LIMITS;
    uint32_t faults = BMS_FAULT_NONE;

    if (v_cell > lim->v_ovp_max) {
        faults |= BMS_FAULT_OVP;
    }
    if (v_cell < lim->v_uvp_min) {
        faults |= BMS_FAULT_UVP;
    }
    if (current_a > lim->i_ocp_discharge_max) {
        faults |= BMS_FAULT_OCP_DISCHARGE;
    }
    if (current_a < lim->i_ocp_charge_min) {
        faults |= BMS_FAULT_OCP_CHARGE;
    }
    if (temp_c > lim->temp_otp_max) {
        faults |= BMS_FAULT_OTP;
    }
    if (temp_c < lim->temp_utp_min) {
        faults |= BMS_FAULT_UTP;
    }

    return faults;
}

#endif /* BMS_EKF_CORE_H */
