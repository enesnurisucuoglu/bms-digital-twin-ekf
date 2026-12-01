"""Publication-grade dark-theme visualizations for the BMS Digital Twin & EKF suite.

All figures use a dark slate theme (#0d1117 / #161b22) with high-contrast neon
accents and render headlessly via Matplotlib's Agg backend at 180 DPI.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

# ── Palette & Theme Constants ────────────────────────────────────────────────
BG_DARK = "#0d1117"
BG_PANEL = "#161b22"
BORDER_COLOR = "#30363d"
GRID_COLOR = "#21262d"
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED = "#8b949e"

CYAN = "#00e5ff"
EMERALD = "#10b981"
AMBER = "#f59e0b"
CORAL = "#ff5e7e"
VIOLET = "#a78bfa"

DPI = 180


def _apply_dark_theme() -> None:
    """Configure Matplotlib rcParams for dark-slate publication figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": BG_PANEL,
            "axes.edgecolor": BORDER_COLOR,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.85,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_PRIMARY,
            "legend.facecolor": BG_DARK,
            "legend.edgecolor": BORDER_COLOR,
            "legend.labelcolor": TEXT_PRIMARY,
            "legend.framealpha": 0.9,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "lines.linewidth": 1.8,
            "savefig.facecolor": BG_DARK,
            "savefig.edgecolor": BG_DARK,
            "savefig.dpi": DPI,
        }
    )


def _style_axis(ax: plt.Axes) -> None:
    """Apply consistent spine and tick styling to an axis."""
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(BORDER_COLOR)
        ax.spines[spine].set_linewidth(0.9)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)


def _ensure_parent_dir(out_path: str | os.PathLike[str]) -> Path:
    """Ensure parent directory exists and return resolved Path."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _as_percent(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return array scaled to [0, 100]% if inputs are fractional [0, 1]."""
    a = np.asarray(arr, dtype=float)
    if a.size > 0 and np.nanmax(np.abs(a)) <= 1.5:
        return a * 100.0, True
    return a, False


def plot_ocv_and_ecm(
    soc_grid: Sequence[float] | np.ndarray,
    ocv_grid: Sequence[float] | np.ndarray,
    docv_grid: Sequence[float] | np.ndarray,
    t_pulse: Sequence[float] | np.ndarray,
    v_pulse: Sequence[float] | np.ndarray,
    i_pulse: Sequence[float] | np.ndarray,
    out_path: str | os.PathLike[str],
) -> Path:
    """Plot OCV(SoC) + dOCV/dSoC curve alongside 2-RC ECM pulse response.

    Parameters
    ----------
    soc_grid : array-like
        State-of-Charge grid (fractional [0, 1] or percentage [0, 100]).
    ocv_grid : array-like
        Open-Circuit Voltage [V] evaluated on ``soc_grid``.
    docv_grid : array-like
        Derivative dOCV/dSoC [V per unit SoC] evaluated on ``soc_grid``.
    t_pulse : array-like
        Time vector [s] for the dynamic/HPPC pulse response.
    v_pulse : array-like
        Cell terminal voltage [V] during the pulse test.
    i_pulse : array-like
        Applied current [A] during the pulse test (positive = discharge).
    out_path : str or PathLike
        Output PNG file path.
    """
    _apply_dark_theme()
    path = _ensure_parent_dir(out_path)

    soc_pct, _ = _as_percent(np.asarray(soc_grid, dtype=float))
    ocv = np.asarray(ocv_grid, dtype=float)
    docv = np.asarray(docv_grid, dtype=float)
    t_p = np.asarray(t_pulse, dtype=float)
    v_p = np.asarray(v_pulse, dtype=float)
    i_p = np.asarray(i_pulse, dtype=float)

    fig = plt.figure(figsize=(13.5, 5.4), dpi=DPI)
    gs = gridspec.GridSpec(
        2, 2, figure=fig, width_ratios=[1.05, 1.15], height_ratios=[1.35, 1.0], wspace=0.28, hspace=0.14
    )

    # Left panel: OCV(SoC) and dOCV/dSoC
    ax_ocv = fig.add_subplot(gs[:, 0])
    _style_axis(ax_ocv)
    l1 = ax_ocv.plot(soc_pct, ocv, color=CYAN, lw=2.3, label="OCV(SoC) [V]")
    ax_ocv.fill_between(soc_pct, np.min(ocv) - 0.05, ocv, color=CYAN, alpha=0.08)
    ax_ocv.set_xlabel("State of Charge [%]")
    ax_ocv.set_ylabel("Open-Circuit Voltage [V]", color=CYAN)
    ax_ocv.tick_params(axis="y", colors=CYAN)
    ax_ocv.set_xlim(float(np.min(soc_pct)), float(np.max(soc_pct)))
    ax_ocv.set_ylim(float(np.min(ocv)) - 0.08, float(np.max(ocv)) + 0.08)
    ax_ocv.set_title("NMC Cell OCV–SoC Curve & Jacobian Sensitivity")

    ax_docv = ax_ocv.twinx()
    ax_docv.spines["top"].set_visible(False)
    ax_docv.spines["left"].set_visible(False)
    ax_docv.spines["bottom"].set_visible(False)
    ax_docv.spines["right"].set_color(AMBER)
    ax_docv.spines["right"].set_linewidth(0.9)
    ax_docv.grid(False)
    l2 = ax_docv.plot(soc_pct, docv, color=AMBER, lw=1.7, ls="--", label="dOCV/dSoC [V/1]")
    ax_docv.set_ylabel("dOCV / dSoC [V / unit SoC]", color=AMBER)
    ax_docv.tick_params(axis="y", colors=AMBER, labelsize=8.5)

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax_ocv.legend(lines, labels, loc="upper left", fontsize=8.5)

    # Right-top panel: Terminal Voltage pulse response
    ax_v = fig.add_subplot(gs[0, 1])
    _style_axis(ax_v)
    ax_v.plot(t_p, v_p, color=EMERALD, lw=2.0, label="Terminal Voltage $V_t(t)$")
    ax_v.set_ylabel("Voltage [V]")
    ax_v.set_title("2-RC Equivalent Circuit Dynamic Pulse Response")
    ax_v.tick_params(axis="x", labelbottom=False)
    ax_v.legend(loc="upper right", fontsize=8.5)

    # Right-bottom panel: Applied Current profile
    ax_i = fig.add_subplot(gs[1, 1], sharex=ax_v)
    _style_axis(ax_i)
    ax_i.step(t_p, i_p, where="post", color=CORAL, lw=1.7, label="Load Current $I(t)$")
    ax_i.fill_between(t_p, 0.0, i_p, step="post", color=CORAL, alpha=0.18)
    ax_i.axhline(0.0, color=TEXT_MUTED, lw=0.8, ls=":")
    ax_i.set_xlabel("Time [s]")
    ax_i.set_ylabel("Current [A]")
    ax_i.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Li-Ion 2-RC Equivalent Circuit Model — Electrochemical & Transient Characterization",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.98,
    )
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.07, right=0.95)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_ekf_vs_coulomb(
    t: Sequence[float] | np.ndarray,
    soc_true: Sequence[float] | np.ndarray,
    soc_ekf: Sequence[float] | np.ndarray,
    soc_cc: Sequence[float] | np.ndarray,
    soc_std: Sequence[float] | np.ndarray,
    out_path: str | os.PathLike[str],
) -> Path:
    """Compare EKF SoC tracking (±3σ band) against open-loop Coulomb Counting.

    Highlights recovery from large initial SoC error (e.g., 20%) and immunity
    to current sensor bias drift.
    """
    _apply_dark_theme()
    path = _ensure_parent_dir(out_path)

    t_arr = np.asarray(t, dtype=float)
    s_true, scaled = _as_percent(np.asarray(soc_true, dtype=float))
    s_ekf = np.asarray(soc_ekf, dtype=float) * (100.0 if scaled else 1.0)
    s_cc = np.asarray(soc_cc, dtype=float) * (100.0 if scaled else 1.0)
    s_std = np.asarray(soc_std, dtype=float) * (100.0 if scaled else 1.0)

    err_ekf = s_ekf - s_true
    err_cc = s_cc - s_true

    # Compute steady-state (after initial 10% of trace) and full RMSE
    n_ss = max(1, int(0.1 * len(t_arr)))
    rmse_ekf_full = float(np.sqrt(np.mean(err_ekf**2)))
    rmse_ekf_ss = float(np.sqrt(np.mean(err_ekf[n_ss:] ** 2)))
    rmse_cc_full = float(np.sqrt(np.mean(err_cc**2)))
    init_err = float(abs(err_ekf[0]))

    fig = plt.figure(figsize=(13.0, 6.6), dpi=DPI)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.85, 1.0], hspace=0.14)

    # Top subplot: SoC trajectories
    ax1 = fig.add_subplot(gs[0])
    _style_axis(ax1)
    upper = np.clip(s_ekf + 3.0 * s_std, 0.0, 100.0)
    lower = np.clip(s_ekf - 3.0 * s_std, 0.0, 100.0)

    ax1.fill_between(t_arr, lower, upper, color=CYAN, alpha=0.18, label="EKF ±3σ Confidence Band")
    ax1.plot(t_arr, s_true, color=TEXT_PRIMARY, lw=2.2, ls="-", label="Ground-Truth SoC", zorder=4)
    ax1.plot(t_arr, s_ekf, color=CYAN, lw=1.9, label="EKF Estimated SoC", zorder=5)
    ax1.plot(t_arr, s_cc, color=CORAL, lw=1.7, ls="--", label="Coulomb Counting (Biased)", zorder=3)

    ax1.set_ylabel("State of Charge [%]")
    ax1.set_title("Extended Kalman Filter vs. Open-Loop Coulomb Counting (Biased Current + Noisy Voltage)")
    ax1.tick_params(axis="x", labelbottom=False)
    ax1.set_ylim(max(0.0, float(np.min([s_true, s_ekf, s_cc])) - 5.0), min(105.0, float(np.max([s_true, s_ekf, s_cc])) + 6.0))
    ax1.legend(loc="upper right", fontsize=8.8, ncol=2)

    stats_text = (
        f"Init SoC Error:  {init_err:.1f}%\n"
        f"EKF RMSE (Full): {rmse_ekf_full:.2f}%\n"
        f"EKF RMSE (SS):   {rmse_ekf_ss:.2f}%\n"
        f"CC  RMSE (Full): {rmse_cc_full:.2f}%"
    )
    ax1.text(
        0.015,
        0.06,
        stats_text,
        transform=ax1.transAxes,
        fontsize=8.5,
        family="monospace",
        color=TEXT_PRIMARY,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=BG_DARK, edgecolor=BORDER_COLOR, alpha=0.92),
    )

    # Bottom subplot: Estimation Error
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    _style_axis(ax2)
    ax2.axhline(0.0, color=TEXT_MUTED, lw=0.9, ls=":")
    ax2.fill_between(t_arr, -3.0 * s_std, 3.0 * s_std, color=CYAN, alpha=0.16, label="±3σ Bound")
    ax2.plot(t_arr, err_ekf, color=CYAN, lw=1.7, label="EKF Error")
    ax2.plot(t_arr, err_cc, color=CORAL, lw=1.6, ls="--", label="Coulomb Counting Error")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("SoC Error [%]")
    ax2.legend(loc="lower left", fontsize=8.5, ncol=3)

    fig.subplots_adjust(top=0.92, bottom=0.09, left=0.075, right=0.97)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_thermal_and_derating(
    t: Sequence[float] | np.ndarray,
    temp_c: Sequence[float] | np.ndarray,
    current_cmd: Sequence[float] | np.ndarray,
    current_actual: Sequence[float] | np.ndarray,
    t_derate: float,
    t_otp: float,
    out_path: str | os.PathLike[str],
) -> Path:
    """Plot cell thermal trajectory, derating/OTP thresholds, and current limiting."""
    _apply_dark_theme()
    path = _ensure_parent_dir(out_path)

    t_arr = np.asarray(t, dtype=float)
    temp = np.asarray(temp_c, dtype=float)
    i_cmd = np.asarray(current_cmd, dtype=float)
    i_act = np.asarray(current_actual, dtype=float)

    fig = plt.figure(figsize=(13.0, 6.4), dpi=DPI)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.25, 1.0], hspace=0.16)

    # Top: Temperature & safety thresholds
    ax1 = fig.add_subplot(gs[0])
    _style_axis(ax1)
    y_max = max(float(np.max(temp)) + 5.0, float(t_otp) + 6.0)
    y_min = min(float(np.min(temp)) - 3.0, 18.0)

    ax1.axhspan(t_derate, t_otp, color=AMBER, alpha=0.09, label=f"Thermal Derating Zone ({t_derate:.0f}–{t_otp:.0f} °C)")
    ax1.axhspan(t_otp, y_max, color=CORAL, alpha=0.13, label=f"OTP Fault Cutoff Zone (>{t_otp:.0f} °C)")
    ax1.axhline(t_derate, color=AMBER, lw=1.3, ls="--")
    ax1.axhline(t_otp, color=CORAL, lw=1.4, ls="--")
    ax1.plot(t_arr, temp, color=AMBER, lw=2.2, label="Cell Core Temperature [°C]")

    peak_idx = int(np.argmax(temp))
    ax1.scatter([t_arr[peak_idx]], [temp[peak_idx]], color=CORAL, s=42, zorder=6)
    ax1.annotate(
        f"Peak: {temp[peak_idx]:.1f} °C",
        xy=(t_arr[peak_idx], temp[peak_idx]),
        xytext=(10, -16),
        textcoords="offset points",
        color=CORAL,
        fontsize=8.5,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0),
    )

    ax1.set_ylim(y_min, y_max)
    ax1.set_ylabel("Temperature [°C]")
    ax1.set_title("High-C Thermal Stress Test — Lumped Thermal Model & BMS Power Derating / OTP")
    ax1.tick_params(axis="x", labelbottom=False)
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2)

    # Bottom: Commanded vs Actual Current
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    _style_axis(ax2)
    ax2.plot(t_arr, i_cmd, color=TEXT_MUTED, lw=1.6, ls="--", label="Requested Load Current [A]")
    ax2.plot(t_arr, i_act, color=CYAN, lw=2.0, label="BMS-Enforced Current [A]")
    ax2.fill_between(
        t_arr,
        i_act,
        i_cmd,
        where=np.abs(i_cmd - i_act) > 1e-3,
        color=CORAL,
        alpha=0.22,
        interpolate=True,
        label="Derated / Cut-Off Margin",
    )
    ax2.axhline(0.0, color=TEXT_MUTED, lw=0.8, ls=":")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Current [A]")
    ax2.legend(loc="upper right", fontsize=8.5, ncol=3)

    fig.subplots_adjust(top=0.92, bottom=0.09, left=0.075, right=0.97)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_4s_balancing_and_fsm(
    t: Sequence[float] | np.ndarray,
    cell_v_matrix: Sequence[Sequence[float]] | np.ndarray,
    v_spread: Sequence[float] | np.ndarray,
    bleed_counts: Sequence[int | float] | np.ndarray,
    out_path: str | os.PathLike[str],
) -> Path:
    """Plot 4S1P pack cell voltages, voltage spread reduction, and bleed duty counts."""
    _apply_dark_theme()
    path = _ensure_parent_dir(out_path)

    t_arr = np.asarray(t, dtype=float)
    v_mat = np.asarray(cell_v_matrix, dtype=float)
    if v_mat.ndim == 2 and v_mat.shape[0] != len(t_arr) and v_mat.shape[1] == len(t_arr):
        v_mat = v_mat.T

    n_cells = v_mat.shape[1] if v_mat.ndim == 2 else 1
    spread_raw = np.asarray(v_spread, dtype=float)
    # Convert Volts to millivolts if spread is clearly in Volts
    spread_mv = spread_raw * 1000.0 if np.nanmax(np.abs(spread_raw)) < 2.5 else spread_raw
    bleeds = np.asarray(bleed_counts, dtype=float)

    cell_colors = [CYAN, EMERALD, AMBER, VIOLET, CORAL]

    fig = plt.figure(figsize=(13.2, 6.6), dpi=DPI)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.25, 1.0], width_ratios=[1.35, 0.85], hspace=0.24, wspace=0.22)

    # Top spanning: 4S Cell Voltages
    ax_top = fig.add_subplot(gs[0, :])
    _style_axis(ax_top)
    for idx in range(n_cells):
        c = cell_colors[idx % len(cell_colors)]
        ax_top.plot(t_arr, v_mat[:, idx], color=c, lw=1.9, label=f"Cell {idx + 1}")
    ax_top.set_ylabel("Cell Voltage [V]")
    ax_top.set_xlabel("Time [s]")
    ax_top.set_title("4S1P Battery Pack — Individual Cell Voltages Under Passive Bleed Balancing")
    ax_top.legend(loc="upper right", fontsize=8.8, ncol=n_cells)

    # Bottom-left: Pack Voltage Spread (mV)
    ax_sp = fig.add_subplot(gs[1, 0])
    _style_axis(ax_sp)
    ax_sp.plot(t_arr, spread_mv, color=CORAL, lw=2.0, label="Pack Spread $\\Delta V = V_{\\max} - V_{\\min}$")
    ax_sp.fill_between(t_arr, 0.0, spread_mv, color=CORAL, alpha=0.14)
    ax_sp.set_xlabel("Time [s]")
    ax_sp.set_ylabel("Voltage Spread [mV]")
    ax_sp.set_title("Inter-Cell Voltage Imbalance Convergence")
    ax_sp.legend(loc="upper right", fontsize=8.5)

    if len(spread_mv) >= 2:
        ax_sp.text(
            0.02,
            0.12,
            f"Initial ΔV: {spread_mv[0]:.1f} mV  →  Final ΔV: {spread_mv[-1]:.1f} mV",
            transform=ax_sp.transAxes,
            fontsize=8.5,
            family="monospace",
            color=TEXT_PRIMARY,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_DARK, edgecolor=BORDER_COLOR, alpha=0.9),
        )

    # Bottom-right: Bleed Resistor Activity Bar Chart
    ax_bar = fig.add_subplot(gs[1, 1])
    _style_axis(ax_bar)
    x_pos = np.arange(len(bleeds))
    bar_colors = [cell_colors[i % len(cell_colors)] for i in range(len(bleeds))]
    bars = ax_bar.bar(x_pos, bleeds, color=bar_colors, edgecolor=BG_DARK, width=0.58, alpha=0.9)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels([f"Cell {i + 1}" for i in range(len(bleeds))])
    ax_bar.set_ylabel("Active Bleed Steps")
    ax_bar.set_title("Passive Bleed MOSFET Activity")
    ax_bar.grid(axis="x", visible=False)

    max_b = float(np.max(bleeds)) if len(bleeds) > 0 else 1.0
    for bar, val in zip(bars, bleeds):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(0.02 * max_b, 0.5),
            f"{int(round(val))}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=TEXT_PRIMARY,
            fontweight="bold",
        )
    ax_bar.set_ylim(0.0, max_b * 1.18 + 1.0)

    fig.subplots_adjust(top=0.92, bottom=0.09, left=0.07, right=0.97)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_soh_and_residuals(
    t: Sequence[float] | np.ndarray,
    innovations: Sequence[float] | np.ndarray,
    r0_true_arr: Sequence[float] | np.ndarray,
    r0_est_arr: Sequence[float] | np.ndarray,
    out_path: str | os.PathLike[str],
) -> Path:
    """Plot RLS online internal resistance (SoH) tracking and EKF voltage innovations."""
    _apply_dark_theme()
    path = _ensure_parent_dir(out_path)

    t_arr = np.asarray(t, dtype=float)
    innov = np.asarray(innovations, dtype=float)
    r0_true = np.asarray(r0_true_arr, dtype=float)
    r0_est = np.asarray(r0_est_arr, dtype=float)

    # Convert Ohms to mOhm if values are < 1.0
    if np.nanmax(np.abs(r0_true)) < 1.0:
        r0_true_mohm = r0_true * 1000.0
        r0_est_mohm = r0_est * 1000.0
    else:
        r0_true_mohm = r0_true
        r0_est_mohm = r0_est

    # Convert Volts to mV if innovations are < 1.0
    innov_mv = innov * 1000.0 if np.nanmax(np.abs(innov)) < 1.0 else innov

    fig = plt.figure(figsize=(13.2, 6.4), dpi=DPI)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], width_ratios=[2.4, 0.85], hspace=0.25, wspace=0.14)

    # Top spanning: RLS R0 Tracking
    ax_r0 = fig.add_subplot(gs[0, :])
    _style_axis(ax_r0)
    t_r0 = np.linspace(float(t_arr[0]), float(t_arr[-1]), len(r0_true_mohm)) if len(r0_true_mohm) != len(t_arr) else t_arr
    ax_r0.plot(t_r0, r0_true_mohm, color=AMBER, lw=2.1, ls="--", label="True Ohmic Resistance $R_0(t)$ [mΩ]")
    ax_r0.plot(t_r0, r0_est_mohm, color=EMERALD, lw=2.0, label="RLS Estimated $\\hat{R}_0(t)$ [mΩ]")

    r0_err = float(np.sqrt(np.mean((r0_est_mohm - r0_true_mohm) ** 2)))
    ax_r0.set_ylabel("Resistance $R_0$ [mΩ]")
    ax_r0.set_xlabel("Time [s]")
    ax_r0.set_title("Online Recursive Least Squares (RLS) Internal Resistance & SoH Degradation Tracking")
    ax_r0.legend(loc="upper left", fontsize=8.8)
    ax_r0.text(
        0.985,
        0.10,
        f"RLS $R_0$ RMSE: {r0_err:.2f} mΩ\nFinal $\\hat{{R}}_0$: {r0_est_mohm[-1]:.1f} mΩ",
        transform=ax_r0.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        family="monospace",
        color=TEXT_PRIMARY,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=BG_DARK, edgecolor=BORDER_COLOR, alpha=0.9),
    )

    # Bottom-left: EKF Voltage Innovation (Residuals) time series
    ax_res = fig.add_subplot(gs[1, 0])
    _style_axis(ax_res)
    ax_res.axhline(0.0, color=TEXT_MUTED, lw=0.9, ls=":")
    ax_res.plot(t_arr, innov_mv, color=CYAN, lw=1.0, alpha=0.85, label="EKF Innovation $y_k = V_{\\mathrm{meas}} - \\hat{V}_k$")
    mu_res = float(np.mean(innov_mv))
    std_res = float(np.std(innov_mv))
    ax_res.axhline(mu_res + 3.0 * std_res, color=CORAL, lw=1.0, ls="--", alpha=0.75, label="±3σ Residual Envelope")
    ax_res.axhline(mu_res - 3.0 * std_res, color=CORAL, lw=1.0, ls="--", alpha=0.75)
    ax_res.set_xlabel("Time [s]")
    ax_res.set_ylabel("Innovation [mV]")
    ax_res.set_title("EKF Voltage Innovation (Measurement Residual) Consistency")
    ax_res.legend(loc="upper right", fontsize=8.2)

    # Bottom-right: Innovation Histogram
    ax_hist = fig.add_subplot(gs[1, 1], sharey=ax_res)
    _style_axis(ax_hist)
    ax_hist.hist(innov_mv, bins=32, orientation="horizontal", color=CYAN, alpha=0.65, edgecolor=BG_DARK)
    ax_hist.axhline(0.0, color=TEXT_MUTED, lw=0.9, ls=":")
    ax_hist.set_xlabel("Count")
    ax_hist.set_title("Residual Dist.")
    ax_hist.tick_params(axis="y", labelleft=False)
    ax_hist.text(
        0.95,
        0.94,
        f"μ = {mu_res:.2f} mV\nσ = {std_res:.2f} mV",
        transform=ax_hist.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        family="monospace",
        color=TEXT_PRIMARY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_DARK, edgecolor=BORDER_COLOR, alpha=0.9),
    )

    fig.subplots_adjust(top=0.92, bottom=0.09, left=0.07, right=0.97)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path
