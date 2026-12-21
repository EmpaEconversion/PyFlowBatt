"""Analyse and plot functions for CV/CVA measurements.

CV = Cyclic Voltammetry
CVA = Cyclic Voltammetry Advanced (EC-lab technique)
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

MIN_R2 = 0.8
V_LIMIT_STEP = 0.005  # default v_ mid: round sweep limits to 5 mV
V_TOL_FRACTION = 0.1  # default v_tol as a fraction of the sweep width


def _sweep_window(
    swept_voltage: pd.Series, v_med: float | None, v_tol: float | None
) -> tuple[float, float]:
    """Fill in whichever of v_med and v_tol is None from the limits of the voltage sweeps."""
    if v_med is None or v_tol is None:
        if swept_voltage.empty:
            msg = "no voltage sweeps found after the first step"
            raise ValueError(msg)
        v_low = round(swept_voltage.min() / V_LIMIT_STEP) * V_LIMIT_STEP
        v_high = round(swept_voltage.max() / V_LIMIT_STEP) * V_LIMIT_STEP
        logger.info("CV sweeps between %.3f V and %.3f V", v_low, v_high)
        # Rounding removes floating point noise
        if v_med is None:
            v_med = round((v_low + v_high) / 2, 6)
        if v_tol is None:
            v_tol = round((v_high - v_low) * V_TOL_FRACTION, 6)
    logger.info("CV currents averaged over %g +- %g V", v_med, v_tol)
    return v_med, v_tol


def _get_capacitance_from_cv(cv_df: pd.DataFrame) -> tuple[float, float, float]:
    """Fit a straight line to get the capacitance from cyclic voltammetry."""
    # Round scan rate to 2 sig figs to group
    power = 10 ** np.floor(np.log10(np.abs(cv_df["Scan rate / V s⁻¹"])))
    cv_df["Scan rate rounded / V s⁻¹"] = np.round(cv_df["Scan rate / V s⁻¹"] / power, 1) * power

    # Make mask of largest cycle in each scan rate rounded group
    mask = (
        cv_df.groupby("Scan rate rounded / V s⁻¹")["CV Cycle"].transform("max") == cv_df["CV Cycle"]
    )

    # Do a linear fit of the Idiff/2 to get the capacitance
    # dy/dx is capacitance in mA s / V = mC / V = mF
    x = cv_df[mask]["Scan rate rounded / V s⁻¹"]
    y = cv_df[mask]["∆I / A"] / 2
    capacitance_mF, intercept_mA = np.polyfit(x, y, 1)

    # R-squared sanity check
    y_pred = capacitance_mF * x + intercept_mA
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot

    return capacitance_mF, intercept_mA, r2


def analyse(
    df: pd.DataFrame,
    v_med: float | None = None,
    v_tol: float | None = None,
    min_r2: float = MIN_R2,
) -> tuple[pd.DataFrame, pd.DataFrame, float | None]:
    """Analyse cyclic voltammetry data, find capacitance from scan-rate vs current difference.

    Currents are averaged over v_med +- v_tol (V), by default the middle of the sweep +- 10%.
    """
    v_col = "Set Voltage / V" if "Set Voltage / V" in df.columns else "Voltage / V"
    results = []
    cycle = 1
    dv = df[v_col].groupby(df["Cycle Count / 1"]).diff()
    dt = df["Unix Time / s"].groupby(df["Cycle Count / 1"]).diff()
    rate = np.nan_to_num(dv / dt)
    df["Scan rate / V s⁻¹"] = dv / dt
    df["CV Cycle / 1"] = 0
    after_first_step = df["Step Count / 1"] >= 2
    v_med, v_tol = _sweep_window(df.loc[after_first_step & (rate != 0), v_col], v_med, v_tol)
    full_mask = np.zeros_like(df["Voltage / V"], dtype=bool)
    for group, _gdf in df.groupby("Cycle Count / 1"):
        mask = (df["Cycle Count / 1"] == group) & (rate != 0)
        full_mask = full_mask | mask
        if sum(mask) < 10:
            continue  # Not enough points
        gdf = df[mask]

        # Extract some values
        upscan_mask = (
            (gdf["Scan rate / V s⁻¹"] > 0)
            & (gdf[v_col] > v_med - v_tol)
            & (gdf[v_col] < v_med + v_tol)
        )
        upward_scan_current = np.mean(gdf["Current / A"][upscan_mask])
        downscan_mask = (
            (gdf["Scan rate / V s⁻¹"] < 0)
            & (gdf[v_col] > v_med - v_tol)
            & (gdf[v_col] < v_med + v_tol)
        )
        downward_scan_current = np.mean(gdf["Current / A"][downscan_mask])
        current_diff = upward_scan_current - downward_scan_current
        scan_rate = np.median(abs(gdf["Scan rate / V s⁻¹"][upscan_mask | downscan_mask]))
        if not np.isnan(upward_scan_current) and not np.isnan(downward_scan_current):
            results.append(
                {
                    "I upsweep / A": upward_scan_current,
                    "I downsweep / A": downward_scan_current,
                    "∆I / A": current_diff,
                    "Scan rate / V s⁻¹": scan_rate,
                    "CV Cycle": cycle,
                    "∆I window min / V": round(v_med - v_tol, 6),
                    "∆I window max / V": round(v_med + v_tol, 6),
                }
            )
            df.loc[mask, "CV Cycle / 1"] = cycle
            cycle = cycle + 1

    cv_df = pd.DataFrame(results)
    capacitance_F, _intercept_mA, r2 = _get_capacitance_from_cv(cv_df)
    capacitance_mF = capacitance_F * 1000

    # Only take data after the first step
    full_mask = after_first_step & full_mask

    if r2 < min_r2:
        logger.warning(
            "CV fit R² value is very low (%.3f<%s), not reporting capacitance", r2, min_r2
        )
        return df[full_mask], cv_df, None
    return df[full_mask], cv_df, capacitance_mF


def plot(df: pd.DataFrame, cv_df: pd.DataFrame, min_r2: float = MIN_R2) -> tuple[Figure, Axes]:
    """Plot cyclic voltammetry data."""
    fig, ax = plt.subplots(ncols=2)
    min_sweep = min(cv_df["Scan rate / V s⁻¹"])
    max_sweep = max(cv_df["Scan rate / V s⁻¹"])
    for group, group_df in df.groupby("CV Cycle / 1"):
        if group > 0:
            rate = cv_df["Scan rate rounded / V s⁻¹"][cv_df["CV Cycle"] == group].iloc[0]
            color_val = (rate - min_sweep) / (max_sweep - min_sweep)
            ax[0].plot(
                group_df["Voltage / V"],
                group_df["Current / A"],
                color=plt.cm.turbo(color_val),
            )
    ax[0].set_xlabel("Voltage / V")
    ax[0].set_ylabel("Current / A")
    lo, hi = np.percentile(df["Current / A"], [0.02, 99.98])
    pad = (hi - lo) * 0.05
    ax[0].set_ylim(lo - pad, hi + pad)

    for i, row in cv_df.iterrows():
        color_val = (row["Scan rate / V s⁻¹"] - min_sweep) / (max_sweep - min_sweep)
        ax[1].plot(
            row["Scan rate / V s⁻¹"],
            row["∆I / A"] / 2,
            "o",
            color=plt.cm.turbo(color_val),
            label="Data" if i == 1 else None,
        )
    ax[1].set_xlabel("Scan rate / V s⁻¹")
    ax[1].set_ylabel("∆I/2 / A")

    m, c, r2 = _get_capacitance_from_cv(cv_df)
    if r2 > min_r2:
        label = "Fit"
        style = "k-"
        r2_text = f"R² = {r2:.3f}"
    else:
        label = "Fit (bad)"
        style = "k--"
        r2_text = f"R² = {r2:.3f}\n(<{min_r2}, result ignored)"
    ax[1].plot(cv_df["Scan rate / V s⁻¹"], m * cv_df["Scan rate / V s⁻¹"] + c, style, label=label)
    ax[1].legend()
    ax[1].text(0.95, 0.05, r2_text, transform=ax[1].transAxes, ha="right", va="bottom")
    fig.tight_layout()
    return fig, ax
