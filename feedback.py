#!/usr/bin/env python3
"""
@author: Fredrik Bergelv

Radiative feedback and cloud radiative effect analysis
for Snowball Earth and abrupt CO2 experiments.
"""

import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

from scipy.stats import linregress
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset


# ============================================================
# SETTINGS
# ============================================================

data_dir = "data/"
output_dir = "plots/"
os.makedirs(output_dir, exist_ok=True)

co2_factor = 2

snow_file = data_dir + "sbe_mpiom_temp-ice_echam-ice-snow_jsbach_snow_echam6_BOT_annual_global_mean.nc"
co2_file = data_dir + f"abrupt{co2_factor}xCO2_echam6_BOT_annual_global_mean.nc"
ctrl_file = data_dir + "piControl-CR-course_echam6_BOT_20yr_global_mean.nc"

SKIP_SNOW = 2
SKIP_CO2 = 0

SIGMA = 5.670374419e-8
S0 = 1361.0

COLOR_TOTAL = "C4"
COLOR_LW = "C2"
COLOR_SW = "C3"

co2_label = f"Abrupt {co2_factor}xCO2"
co2_latex = rf"Abrupt ${co2_factor}\times\text{{CO}}_2$"

# Keep the original regression-line range
xfit = np.linspace(-90, 5, 100)

# Subfigure labels
label_fontsize = 12
label_fontweight = "bold"
label_x = 0.023
label_y = 1.03


# ============================================================
# LOAD DATA
# ============================================================

ds_snow = xr.open_dataset(snow_file)
ds_co2 = xr.open_dataset(co2_file)
ds_ctrl = xr.open_dataset(ctrl_file)


# ============================================================
# CONTROL REFERENCE VALUES
# ============================================================

Ts_ctrl = float(ds_ctrl["tsurf"].mean().values)
OLR_ctrl = float((-ds_ctrl["trad0"]).mean().values)

alpha_ctrl = float(ds_ctrl["albedo"].mean().values)
epsilon_ctrl = OLR_ctrl / (SIGMA * Ts_ctrl**4)

Tctrl_C = Ts_ctrl - 273.15

CRE_LW_ctrl = float((ds_ctrl["trad0"] - ds_ctrl["traf0"]).mean().values)
CRE_SW_ctrl = float((ds_ctrl["srad0"] - ds_ctrl["sraf0"]).mean().values)
CRE_total_ctrl = CRE_LW_ctrl + CRE_SW_ctrl

alpha_planetary_ctrl = float((-ds_ctrl["srad0u"] / (ds_ctrl["srad0"] - ds_ctrl["srad0u"])).mean().values)

print("\nCONTROL REFERENCE")
print("-----------------")
print(f"Surface temperature: {Ts_ctrl:.3f} K ({Tctrl_C:.3f} °C)")
print(f"Surface albedo:      {alpha_ctrl:.4f}")
print(f"Planetary albedo:    {alpha_planetary_ctrl:.4f}")
print(f"Effective emissivity:{epsilon_ctrl:.4f}")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_array(ds, variable):
    return np.asarray(ds[variable].values).squeeze().reshape(-1)


def safe_linregress(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    x_valid = x[valid]
    y_valid = y[valid]

    if len(x_valid) < 2:
        raise ValueError("Not enough valid data points for regression.")

    return linregress(x_valid, y_valid)


def style_axes(ax):
    # Make sure y=0 is inside the visible y-range so the x-axis can sit there
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(min(ymin, 0), max(ymax, 0))

    # No box: remove top and right spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Left and bottom spines sit at x=0 and y=0, solid black
    for side in ["left", "bottom"]:
        ax.spines[side].set_position(("data", 0))
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(1.2)
        ax.spines[side].set_linestyle("-")

    # No grid
    ax.grid(False)

    # Keep axis labels at the outer edges of the panel, away from the data
    ax.xaxis.set_label_coords(0.5, -0.08)
    #ax.yaxis.set_label_coords(-0.08, 0.5)
    ax.yaxis.set_label_coords(1.02, 0.5)
    ax.yaxis.set_label_position("right")


# ============================================================
# RADIATIVE FEEDBACK CALCULATIONS
# ============================================================

def calculate_feedbacks(ds, skip, experiment_name):

    Ts_all = get_array(ds, "tsurf")
    trad_all = get_array(ds, "trad0")
    srad_all = get_array(ds, "srad0")
    srad0u_all = get_array(ds, "srad0u")
    srads_all = get_array(ds, "srads")
    sradsu_all = get_array(ds, "sradsu")
    alpha_all = -sradsu_all / (srads_all - sradsu_all)
    #alpha_all = get_array(ds, "albedo")

    OLR_all = -trad_all

    # Surface albedo
    alpha = alpha_all

    # Planetary albedo
    alpha_planetary = -srad0u_all / (srad_all - srad0u_all)

    # Effective emissivity
    epsilon = OLR_all / (SIGMA * Ts_all**4)

    # Net downward TOA radiation
    N = srad_all + trad_all

    # Temperature anomaly relative to piControl
    dTs = Ts_all - Ts_ctrl

    valid = (np.isfinite(dTs) & np.isfinite(alpha) & np.isfinite(alpha_planetary) & np.isfinite(epsilon) & np.isfinite(N))

    dTs = dTs[valid]
    alpha = alpha[valid]
    alpha_planetary = alpha_planetary[valid]
    epsilon = epsilon[valid]
    Ts = Ts_all[valid]
    N = N[valid]

    if skip >= len(dTs) - 1:
        raise ValueError(f"{experiment_name}: SKIP is too large.")

    # Exclude initial points from regressions only
    dTs_fit = dTs[skip:]
    alpha_fit = alpha[skip:]
    alpha_planetary_fit = alpha_planetary[skip:]
    epsilon_fit = epsilon[skip:]
    Ts_fit = Ts[skip:]
    N_fit = N[skip:]

    # Linear regressions
    fit_alpha = safe_linregress(dTs_fit, alpha_fit)
    fit_planetary = safe_linregress(dTs_fit, alpha_planetary_fit)
    fit_epsilon = safe_linregress(dTs_fit, epsilon_fit)
    fit_N = safe_linregress(dTs_fit, N_fit)

    mean_Ts = np.mean(Ts_fit)
    mean_epsilon = np.mean(epsilon_fit)

    # Approximate feedback components
    lambda_alpha = -(S0 / 4.0) * fit_planetary.slope
    lambda_alpha_surface = -(S0 / 4.0) * fit_alpha.slope
    lambda_epsilon = -SIGMA * mean_Ts**4 * fit_epsilon.slope
    lambda_planck = -4.0 * mean_epsilon * SIGMA * mean_Ts**3

    # Direct total radiative response
    lambda_total = fit_N.slope

    # Uncertainties (standard error of the regression slope, scaled like each feedback)
    err_alpha = (S0 / 4.0) * fit_planetary.stderr
    err_alpha_surface = (S0 / 4.0) * fit_alpha.stderr
    err_epsilon = SIGMA * mean_Ts**4 * fit_epsilon.stderr
    err_total = fit_N.stderr

    return {
        "name": experiment_name,
        "dTs": dTs,
        "alpha": alpha,
        "alpha_planetary": alpha_planetary,
        "epsilon": epsilon,
        "N": N,
        "dTs_fit": dTs_fit,
        "alpha_fit": alpha_fit,
        "alpha_planetary_fit": alpha_planetary_fit,
        "epsilon_fit": epsilon_fit,
        "N_fit": N_fit,
        "fit_alpha": fit_alpha,
        "lambda_alpha_surface": lambda_alpha_surface,
        "fit_planetary": fit_planetary,
        "fit_epsilon": fit_epsilon,
        "fit_N": fit_N,
        "lambda_alpha": lambda_alpha,
        "lambda_epsilon": lambda_epsilon,
        "lambda_planck": lambda_planck,
        "lambda_total": lambda_total,
        "mean_Ts": mean_Ts,
        "mean_epsilon": mean_epsilon,
        "skip": skip,
        "err_alpha": err_alpha,
        "err_alpha_surface": err_alpha_surface,
        "err_epsilon": err_epsilon,
        "err_total": err_total,
    }


snow = calculate_feedbacks(ds_snow, SKIP_SNOW, "Snowball")
co2 = calculate_feedbacks(ds_co2, SKIP_CO2, co2_label)


# ============================================================
# PRINT FEEDBACK RESULTS
# ============================================================

print("\nRADIATIVE FEEDBACK PARAMETERS")
print("-----------------------------")

for result in [snow, co2]:
    print(f"\n{result['name']}")
    print(f"Planetary albedo feedback: {result['lambda_alpha']:.4f} W m-2 K-1")
    print(f"Emissivity feedback:       {result['lambda_epsilon']:.4f} W m-2 K-1")
    print(f"Planck feedback:           {result['lambda_planck']:.4f} W m-2 K-1")
    print(f"Total feedback dN/dT:      {result['lambda_total']:.4f} W m-2 K-1")


# ============================================================
# INSET HELPERS
# ============================================================

def format_inset(axins, hline=None, hline_solid=False):
    # No ticks, tick labels or grid inside the inset
    axins.set_xticks([])
    axins.set_yticks([])
    axins.grid(False)

    # Thin grey frame so the inset is still visible as a zoom window
    for spine in axins.spines.values():
        spine.set_color("0.5")
        spine.set_linewidth(0.8)

    # x=0 is always a solid black line
    axins.axvline(0, color="black", linewidth=1.2, linestyle="-")

    # Horizontal reference line: solid black for y=0, dashed grey otherwise
    if hline is not None:
        if hline_solid:
            axins.axhline(hline, color="black", linewidth=1.2, linestyle="-")
        else:
            axins.axhline(hline, color="black", linewidth=0.8, alpha=0.5, linestyle="--")


def add_feedback_inset(ax, variable, fit_key):

    # Smaller zoom factor gives a physically larger inset box
    axins = zoomed_inset_axes(ax, 8, loc="lower center")

    for result, label, color, marker in experiments:

        axins.scatter(result["dTs"], result[variable], color=color, marker=marker, zorder=3)

        fit = result[fit_key]

        axins.plot(xfit, fit.intercept + fit.slope * xfit, "--", color=color, zorder=3)

    # Determine zoom limits from CO2 data
    x = co2["dTs"]
    y = co2[variable]

    # Extra padding so the data do not touch the inset edges
    xpad = max((np.max(x) - np.min(x)) * 0.25, 0.75)
    ypad = max((np.max(y) - np.min(y)) * 0.30, 0.008)

    axins.set_xlim(np.min(x) - xpad, np.max(x) + xpad)
    axins.set_ylim(np.min(y) - ypad, np.max(y) + ypad)

    format_inset(axins, hline=1)

    mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.5", linewidth=0.8)

def add_panel_label(ax, text):
    ax.text(
        label_x,
        label_y,
        text,
        transform=ax.transAxes,
        fontsize=label_fontsize,
        fontweight=label_fontweight,
        ha="left",
        va="bottom",
        color="black",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=2),
        zorder=10,
    )


# ============================================================
# FIGURE 1: SURFACE ALBEDO AND EFFECTIVE EMISSIVITY
# ============================================================

experiments = [
    (snow, "Snowball", "C0", "o"),
    (co2, co2_label, "C1", "s"),
]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))


# ------------------------------------------------------------
# Surface albedo
# ------------------------------------------------------------

ax = axes[0]

for result, label, color, marker in experiments:

    ax.scatter(result["dTs"], result["alpha"], color=color, marker=marker, label=label, zorder=3)

    fit = result["fit_alpha"]

    ax.plot(xfit, fit.intercept + fit.slope * xfit, "--", color=color, label=f"{label} linear fit", zorder=3)

ax.axhline(1, color="black", linewidth=0.8, alpha=0.5, linestyle="--")

ax.set_xlabel(r"Global mean surface temperature change [$^\circ$C]", fontsize=12)
ax.set_ylabel("Surface albedo", fontsize=12)

ax.set_title("Surface Albedo Response", fontsize=14)
ax.set_xlim(-90, 5)
ax.set_ylim(0, 1.1)
legend = ax.legend(fontsize=10, loc="upper left")
legend.get_frame().set_facecolor('whitesmoke')
style_axes(ax)
add_panel_label(ax, "(a)")

add_feedback_inset(ax, "alpha", "fit_alpha")


# ------------------------------------------------------------
# Effective emissivity
# ------------------------------------------------------------

ax = axes[1]

for result, label, color, marker in experiments:

    ax.scatter(result["dTs"], result["epsilon"], color=color, marker=marker, label=label, zorder=3)

    fit = result["fit_epsilon"]

    ax.plot(xfit, fit.intercept + fit.slope * xfit, "--", color=color, label=f"{label} linear fit", zorder=3)

ax.axhline(1, color="black", linewidth=0.8, alpha=0.5, linestyle="--")

ax.set_xlabel(r"Global mean surface temperature change [$^\circ$C]", fontsize=12)
ax.set_ylabel("Effective emissivity", fontsize=12)

ax.set_title("Effective Emissivity Response", fontsize=14)
ax.set_xlim(-90, 5)
ax.set_ylim(0, 1.1)
legend = ax.legend(fontsize=10, loc="center left")
legend.get_frame().set_facecolor('whitesmoke')
style_axes(ax)
add_panel_label(ax, "(b)")

add_feedback_inset(ax, "epsilon", "fit_epsilon")

fig.tight_layout()
fig.savefig(output_dir + "radiative_feedback_comparison_CLEAR.png", dpi=300, bbox_inches="tight")
#plt.show()


# ============================================================
# CLOUD RADIATIVE EFFECT CALCULATIONS
# ============================================================

def calculate_cre(ds, skip, experiment_name):

    Ts_all = get_array(ds, "tsurf")

    CRE_LW_all = get_array(ds, "trad0") - get_array(ds, "traf0")
    CRE_SW_all = get_array(ds, "srad0") - get_array(ds, "sraf0")

    CRE_total_all = CRE_LW_all + CRE_SW_all

    dTs_all = Ts_all - Ts_ctrl

    # Subtract piControl reference values
    CRE_LW_all = CRE_LW_all - CRE_LW_ctrl
    CRE_SW_all = CRE_SW_all - CRE_SW_ctrl
    CRE_total_all = CRE_total_all - CRE_total_ctrl

    valid = (np.isfinite(dTs_all) & np.isfinite(CRE_LW_all) & np.isfinite(CRE_SW_all) & np.isfinite(CRE_total_all))

    dTs = dTs_all[valid]
    CRE_LW = CRE_LW_all[valid]
    CRE_SW = CRE_SW_all[valid]
    CRE_total = CRE_total_all[valid]

    if skip >= len(dTs) - 1:
        raise ValueError(f"{experiment_name}: CRE SKIP is too large.")

    dTs_fit = dTs[skip:]

    CRE_LW_fit = CRE_LW[skip:]
    CRE_SW_fit = CRE_SW[skip:]
    CRE_total_fit = CRE_total[skip:]

    fits = {
        "CRE_LW": safe_linregress(dTs_fit, CRE_LW_fit),
        "CRE_SW": safe_linregress(dTs_fit, CRE_SW_fit),
        "CRE_total": safe_linregress(dTs_fit, CRE_total_fit),
    }

    return {
        "name": experiment_name,
        "dTs": dTs,
        "dTs_fit": dTs_fit,
        "CRE_LW": CRE_LW,
        "CRE_SW": CRE_SW,
        "CRE_total": CRE_total,
        "fits": fits,
        "skip": skip,
    }


snow_cre = calculate_cre(ds_snow, SKIP_SNOW, "Snowball")
co2_cre = calculate_cre(ds_co2, SKIP_CO2, co2_label)


# ============================================================
# PRINT CLOUD FEEDBACK RESULTS
# ============================================================

print("\nCLOUD FEEDBACK PARAMETERS")
print("-------------------------")

for result in [snow_cre, co2_cre]:

    print(f"\n{result['name']}")

    for variable in ["CRE_LW", "CRE_SW", "CRE_total"]:

        fit = result["fits"][variable]

        print(f"{variable:12s}: {fit.slope:.4f} +/- {fit.stderr:.4f} W m-2 K-1")


# ============================================================
# FIGURE 2: CLOUD RADIATIVE EFFECT
# ============================================================

cre_variables = [
    ("CRE_total", COLOR_TOTAL, "Total CRE"),
    ("CRE_LW", COLOR_LW, "LW CRE"),
    ("CRE_SW", COLOR_SW, "SW CRE"),
]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))


# ------------------------------------------------------------
# Snowball panel
# ------------------------------------------------------------

ax = axes[0]

for variable, color, label in cre_variables:

    x = snow_cre["dTs"]
    y = snow_cre[variable]
    fit = snow_cre["fits"][variable]

    ax.scatter(x, y, color=color, label=label, zorder=3)

    ax.plot(xfit, fit.intercept + fit.slope * xfit, "--", color=color, label=f"{label} linear fit", zorder=3)

ax.set_xlabel(r"Global mean surface temperature change [$^\circ$C]", fontsize=12)
ax.set_ylabel(r"CRE change [W m$^{-2}$]", fontsize=12)

ax.set_title("CRE Snowball", fontsize=14)
ax.set_xlim(-90, 5)
ax.set_ylim(-35, 55)
legend = ax.legend(fontsize=10, loc="center", bbox_to_anchor=(0.7, 0.56))
legend.get_frame().set_facecolor('whitesmoke')
style_axes(ax)
add_panel_label(ax, "(a)")


# ------------------------------------------------------------
# Abrupt CO2 panel
# ------------------------------------------------------------

ax = axes[1]

for variable, color, label in cre_variables:

    x = co2_cre["dTs"]
    y = co2_cre[variable]
    fit = co2_cre["fits"][variable]

    ax.scatter(x, y, color=color, label=label,zorder=3)

    ax.plot(xfit, fit.intercept + fit.slope * xfit, "--", color=color, label=f"{label} linear fit", zorder=3)

ax.set_xlabel(r"Global mean surface temperature change [$^\circ$C]", fontsize=12)
ax.set_ylabel(r"CRE change [W m$^{-2}$]", fontsize=12)

ax.set_title("CRE " + co2_label, fontsize=14)
ax.set_xlim(-90, 5)
ax.set_ylim(-35, 55)
legend = ax.legend(fontsize=10, loc="upper left")
legend.get_frame().set_facecolor('whitesmoke')
style_axes(ax)
add_panel_label(ax, "(b)")


# ------------------------------------------------------------
# CO2 CRE zoom inset
# ------------------------------------------------------------

axins = zoomed_inset_axes(axes[1], 8, loc="lower center")

for variable, color, label in cre_variables:

    x = co2_cre["dTs"]
    y = co2_cre[variable]
    fit = co2_cre["fits"][variable]

    axins.scatter(x, y, color=color, zorder=3)

    axins.plot(xfit, fit.intercept + fit.slope * xfit, "--", color=color, zorder=3)

# Automatically determine zoom limits from CO2 CRE data
x = co2_cre["dTs"]

y_all = np.concatenate([co2_cre[variable] for variable, _, _ in cre_variables])

# Slightly larger padding around the data
xpad = max((np.max(x) - np.min(x)) * 0.25, 0.75)
ypad = max((np.max(y_all) - np.min(y_all)) * 0.30, 0.75)

axins.set_xlim(np.min(x) - xpad, np.max(x) + xpad)
axins.set_ylim(np.min(y_all) - ypad, np.max(y_all) + ypad)

format_inset(axins, hline=0, hline_solid=True)

mark_inset(axes[1], axins, loc1=2, loc2=4, fc="none", ec="0.5", linewidth=0.8)

fig.tight_layout()
fig.savefig(output_dir + "gregory_CRE_comparison_CLEAR.png", dpi=300, bbox_inches="tight")
#plt.show()


# ============================================================
# LATEX TABLE
# ============================================================

# ============================================================
# LATEX TABLE
# ============================================================

def pm(value, error):
    return rf"\num{{{value:.3f}}} $\pm$ \num{{{error:.3f}}}"

def num(value):
    return rf"\num{{{value:.3f}}}"

sc = snow_cre["fits"]
cc = co2_cre["fits"]

print("\n\nLATEX TABLE")
print("-----------")

print(r"\begin{table}[H]")
print(r"\centering")
print(r"\caption{Radiative and cloud feedback parameters for the Snowball Earth and abrupt CO$_2$ experiments.}")
print(r"\label{tab:radiative_feedbacks_CRE}")
print(r"\begin{tabular}{lcc}")
print(r"\hline")
print(rf"\textbf{{Feedback parameter}} [\si{{\watt\per\meter\squared\per\kelvin}}] & \textbf{{Snowball}} & \textbf{{{co2_latex}}} \\")
print(r"\hline")

print("Planetary albedo feedback & " + pm(snow["lambda_alpha"], snow["err_alpha"]) + " & " + pm(co2["lambda_alpha"], co2["err_alpha"]) + r" \\")
print("Surface albedo feedback & " + pm(snow["lambda_alpha_surface"], snow["err_alpha_surface"]) + " & " + pm(co2["lambda_alpha_surface"], co2["err_alpha_surface"]) + r" \\")
print("Emissivity feedback & " + pm(snow["lambda_epsilon"], snow["err_epsilon"]) + " & " + pm(co2["lambda_epsilon"], co2["err_epsilon"]) + r" \\")
print("Planck feedback & " + num(snow["lambda_planck"]) + " & " + num(co2["lambda_planck"]) + r" \\")
print("LW CRE & " + pm(sc["CRE_LW"].slope, sc["CRE_LW"].stderr) + " & " + pm(cc["CRE_LW"].slope, cc["CRE_LW"].stderr) + r" \\")
print("SW CRE & " + pm(sc["CRE_SW"].slope, sc["CRE_SW"].stderr) + " & " + pm(cc["CRE_SW"].slope, cc["CRE_SW"].stderr) + r" \\")
print("Total CRE & " + pm(sc["CRE_total"].slope, sc["CRE_total"].stderr) + " & " + pm(cc["CRE_total"].slope, cc["CRE_total"].stderr) + r" \\")

print(r"\hline")

print(r"\textbf{Total planetary feedback} & \textbf{" + pm(snow["lambda_total"], snow["err_total"]) + r"} & \textbf{" + pm(co2["lambda_total"], co2["err_total"]) + r"} \\")

print(r"\hline")
print(r"\end{tabular}")
print(r"\end{table}")

# ============================================================
# CLOSE DATASETS
# ============================================================

ds_snow.close()
ds_co2.close()
ds_ctrl.close()
