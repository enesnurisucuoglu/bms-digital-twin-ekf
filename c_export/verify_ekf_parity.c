/*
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
            "%.8f %.8f %.8f %.8f\n",
            (double)out.soc_est,
            (double)out.v_pred,
            (double)out.innovation,
            (double)out.soc_std
        );
    }

    return 0;
}
