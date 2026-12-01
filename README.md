# BMS Digital Twin & Extended Kalman Filter (`bms-digital-twin-ekf`)

[![Live Interactive Dashboard](https://img.shields.io/badge/Live_Demo-Vercel-00e5ff?style=for-the-badge&logo=vercel&logoColor=white)](https://bms-digital-twin-ekf.vercel.app)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![C99 MCU Export](https://img.shields.io/badge/C99_Export-Zero_Malloc-10b981?style=for-the-badge&logo=c&logoColor=white)](c_export/bms_ekf_core.h)

A physics-informed **Battery Management System (BMS) Digital Twin** featuring a 2-RC Equivalent Circuit Model (ECM) with coupled lumped thermal dynamics, a 3-state **Extended Kalman Filter (EKF)** for State-of-Charge (SoC) estimation, **Recursive Least Squares (RLS)** online internal resistance ($R_0$) / State-of-Health (SoH) tracking, a **4S1P pack passive-balancing & safety FSM** (OVP / UVP / OCP / OTP / thermal derating), and a **zero-allocation C99 header exporter** verified for numerical parity against Python.

> **Interactive Web Twin:** Explore real-time EV drive cycles, inject sensor bias/noise, and inspect EKF convergence live at **[https://bms-digital-twin-ekf.vercel.app](https://bms-digital-twin-ekf.vercel.app)**.

---

## System Architecture

```mermaid
flowchart LR
    Drive["EV Drive Cycle / Thermal Stress Profile"] --> FSM["BMS Safety FSM (4S1P Pack + Derating + Passive Bleed)"]
    FSM -->|"Enforced Current I(t)"| Plant["2-RC ECM + Lumped Thermal Plant"]
    Plant -->|"Noisy V_meas, Biased I_meas, T_cell"| EKF["3-State EKF (SoC, V1, V2)"]
    Plant -->|"Delta-V / Delta-I"| RLS["Online RLS SoH Estimator (R0 Tracking)"]
    EKF -->|"SoC_hat, +/-3sigma, Innovations"| Viz["Benchmark Suite & Dark-Theme Plots"]
    RLS -->|"R0_hat, SoH%"| Viz
    EKF -->|"Single-Header Export"| C99["c_export/bms_ekf_core.h (MCU-Ready C99)"]
    C99 -->|"gcc Parity Verification"| Viz
```

---

## Mathematical Formulation

### 1. 2-RC Equivalent Circuit & Lumped Thermal Plant

The lithium-ion cell state vector is $x_k = [\mathrm{SoC}_k,\; V_{1,k},\; V_{2,k}]^\top$ with discrete-time dynamics ($\Delta t$):

$$\mathrm{SoC}_{k+1} = \mathrm{SoC}_k - \frac{\eta\,\Delta t}{3600\,Q_{\mathrm{nom}}}\, I_k$$

$$V_{1,k+1} = a_1 V_{1,k} + R_1 (1 - a_1) I_k, \qquad a_1 = \exp\!\left(-\frac{\Delta t}{R_1 C_1}\right)$$

$$V_{2,k+1} = a_2 V_{2,k} + R_2 (1 - a_2) I_k, \qquad a_2 = \exp\!\left(-\frac{\Delta t}{R_2 C_2}\right)$$

$$V_{t,k} = \mathrm{OCV}(\mathrm{SoC}_k) - I_k R_0(T_k) - V_{1,k} - V_{2,k}$$

Ohmic resistance follows an Arrhenius temperature dependence $R_0(T)$, while core temperature $T_k$ evolves via a lumped thermal balance capturing Joule heating ($I_k^2 R_0(T_k) + V_1^2/R_1 + V_2^2/R_2$) and convective cooling to ambient $T_{\mathrm{amb}}$:

$$C_{\mathrm{th}} \frac{dT}{dt} = Q_{\mathrm{gen}}(I, V_1, V_2, T) - \frac{T - T_{\mathrm{amb}}}{R_{\mathrm{th}}}$$

### 2. Extended Kalman Filter (EKF)

Linearizing the nonlinear terminal voltage observation model around the a-priori state $\hat{x}_{k|k-1}$ yields the measurement Jacobian:

$$H_k = \left[\left.\frac{\partial\,\mathrm{OCV}}{\partial\,\mathrm{SoC}}\right|_{\widehat{\mathrm{SoC}}_{k|k-1}},\; -1,\; -1\right]$$

At each step, the EKF performs time update ($\hat{x}_{k|k-1}, P_{k|k-1} = F P_{k-1|k-1} F^\top + Q$), innovation computation ($y_k = V_{\mathrm{meas},k} - h(\hat{x}_{k|k-1}, I_k)$), Kalman gain ($K_k = P_{k|k-1} H_k^\top (H_k P_{k|k-1} H_k^\top + R)^{-1}$), and Joseph-form covariance update for numerical stability.

### 3. Online RLS Internal Resistance ($R_0$) & SoH Tracking

To track impedance growth as the cell ages, a forgetting-factor Recursive Least Squares estimator ($\lambda \in (0.98, 0.999)$) identifies $\hat{R}_0(k)$ directly from high-frequency current step excitation $(\Delta I_k, \Delta V_k)$:

$$\Delta V_{\mathrm{ohmic},k} \approx -R_0\,\Delta I_k \quad\Longrightarrow\quad \mathrm{SoH}_{R_0} = \mathrm{clip}\!\left(100\% \cdot \frac{R_{0,\mathrm{EOL}} - \hat{R}_0}{R_{0,\mathrm{EOL}} - R_{0,\mathrm{BOL}}},\; 0\%,\; 100\%\right)$$

---

## Visual Verification & Benchmark Results

All figures below are generated automatically by [`scripts/run_pipeline.py`](scripts/run_pipeline.py) using [`src/bms_twin/visualize.py`](src/bms_twin/visualize.py).

### 1. OCV–SoC Curve & 2-RC Dynamic Pulse Response
![OCV and 2-RC ECM Response](docs/assets/01_ocv_and_ecm_response.png)

### 2. EKF vs. Open-Loop Coulomb Counting (20% Init Error + 150 mA Bias + 5 mV Noise)
![EKF vs Coulomb Counting](docs/assets/02_ekf_vs_coulomb_counting.png)

### 3. High-C Thermal Stress, Power Derating & OTP Cutoff
![Thermal Stress and Derating](docs/assets/03_thermal_and_derating.png)

### 4. 4S1P Pack Passive Bleed Balancing & Safety FSM
![4S Pack Balancing and FSM](docs/assets/04_4s_pack_balancing_and_fsm.png)

### 5. Online RLS $R_0$ Degradation Tracking & EKF Voltage Innovations
![SoH Degradation and Residuals](docs/assets/05_soh_degradation_and_residuals.png)

### Benchmark Summary

Verified metrics from [`docs/benchmark_results.json`](docs/benchmark_results.json) (reproducible via `python scripts/run_pipeline.py`):

| Benchmark Scenario | Key Metric | Verified Result |
| :--- | :--- | :--- |
| **EV Drive Cycle (20% Init Error, +150 mA Bias, 5 mV Noise)** | EKF Full / Steady-State SoC RMSE | **1.08% / 1.11%** (MAE: **1.10%**, Innovation mean: **0.16 mV**) |
| **Open-Loop Coulomb Counting Baseline** | Full-Cycle SoC RMSE / Final Error | **21.09% RMSE** / **22.15% final error** (**19.5× worse than EKF**) |
| **High-C Thermal Stress Test (`T_derate=45°C`, `T_otp=55°C`)** | Peak Temp & Power Derating | Peak **49.19 °C**, **617 derated steps** (min factor **0.581**), OTP avoided |
| **4S1P Passive Bleed Balancing (`3600 s`)** | Inter-Cell Voltage Spread $\Delta V$ | **70.5 mV → 36.3 mV** (**48.6% reduction**; bleed steps `[3600, 1182, 3600, 0]`) |
| **Online RLS SoH Estimation** | $\hat{R}_0$ Tracking RMSE | **1.19 mΩ** across **174** dynamic current-step updates |
| **C99 Single-Header MCU Export (`gcc` Parity)** | Footprint & Max SoC / Voltage Diff | **872 B Flash / 52 B RAM**; max SoC diff **0.013%** (`1.28e-4`), max $V_{\mathrm{pred}}$ diff **47.1 µV** |

---

## C99 MCU Deployment Guide

Running the pipeline exports a self-contained, zero-`malloc`, MISRA-friendly C99 header to [`c_export/bms_ekf_core.h`](c_export/bms_ekf_core.h) suitable for **STM32**, **TI C2000**, **NXP S32K**, or **ESP32** targets:

```c
#include "bms_ekf_core.h"

static bms_ekf_state_t ekf;

void bms_init(void) {
    bms_ekf_init(&ekf, 0.80f); /* Initial SoC guess */
}

/* Call from deterministic 1 Hz / 10 Hz BMS control loop */
void bms_task_step(float current_a, float voltage_v, float temp_c, float dt_s) {
    bms_ekf_step(&ekf, current_a, voltage_v, temp_c, dt_s);
    float soc_est = ekf.soc;
    float soc_std = bms_ekf_soc_std(&ekf);
    (void)soc_est;
    (void)soc_std;
}
```

The Python exporter (`bms_twin.c_exporter.verify_ekf_c99_parity`) compiles a C99 test harness with `gcc`, replays the exact drive cycle, and asserts numerical parity against the Python `BatteryEKF` reference implementation.

---

## Quick Start

```bash
# 1. Install dependencies
pip install numpy scipy matplotlib

# 2. Run the unit test suite
PYTHONPATH=src MPLCONFIGDIR=/tmp/matplotlib python3 -m unittest discover -s tests -v

# 3. Run the full simulation, C99 parity check, benchmark JSON, and 5-figure pipeline
PYTHONPATH=src MPLCONFIGDIR=/tmp/matplotlib python3 scripts/run_pipeline.py

# 4. Launch the interactive web twin (optional)
cd web && npm install && npm run dev
```

---

## Repository Structure

```text
bms-digital-twin-ekf/
├── src/bms_twin/
│   ├── cell_model.py        # 2-RC ECM, OCV/dOCV polynomial, Arrhenius R0, lumped thermal, drive cycles
│   ├── bms_fsm.py           # 4S1P pack simulator, OVP/UVP/OCP/OTP FSM, derating & passive balancing
│   ├── ekf.py               # 3-state BatteryEKF, Coulomb Counting baseline, RLS SoH estimator
│   ├── c_exporter.py        # Zero-malloc C99 header generator & gcc numerical parity verifier
│   └── visualize.py         # 5 publication-grade dark-slate Matplotlib figures (180 DPI)
├── scripts/
│   └── run_pipeline.py      # End-to-end benchmark, C99 export, JSON report & figure generator
├── c_export/
│   └── bms_ekf_core.h       # Generated MCU-ready C99 EKF header
├── docs/
│   ├── assets/              # Generated 01–05 PNG figures
│   ├── benchmark_results.json
│   └── ci-workflow-template.yml
├── tests/                   # Unit tests for ECM, FSM, EKF, RLS, and C99 parity
└── web/                     # Interactive Next.js / React BMS Digital Twin dashboard
```
