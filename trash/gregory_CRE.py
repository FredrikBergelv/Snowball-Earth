
#!/usr/bin/env python3
"""
@author: Fredrik Bergelv
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import os
from scipy.stats import linregress

# --------------------------------------------------
# Settings
# --------------------------------------------------

data_dir = "data/"
output_dir = "plots/"
os.makedirs(output_dir, exist_ok=True)

snow_file = data_dir + "sbe_mpiom_temp-ice_echam-ice-snow_jsbach_snow_echam6_BOT_annual_global_mean.nc"
co2_file = data_dir + "abrupt16xCO2_echam6_BOT_annual_global_mean.nc"
ctrl_file = data_dir + "piControl-CR-course_echam6_BOT_20yr_global_mean.nc"

SKIP = 2

# Choose your own colors
COLOR_TOTAL = "C4"
COLOR_LW = "C2"
COLOR_SW = "C3"

# --------------------------------------------------
# Load data
# --------------------------------------------------

ds_snow = xr.open_dataset(snow_file)
ds_co2 = xr.open_dataset(co2_file)
ds_ctrl = xr.open_dataset(ctrl_file)

# --------------------------------------------------
# Control reference
# --------------------------------------------------

Tctrl = float((ds_ctrl["tsurf"].squeeze() - 273.15).values)
CRE_LW_ctrl = float((ds_ctrl["trad0"] - ds_ctrl["traf0"]).squeeze().values)
CRE_SW_ctrl = float((ds_ctrl["srad0"] - ds_ctrl["sraf0"]).squeeze().values)
CRE_total_ctrl = CRE_LW_ctrl + CRE_SW_ctrl

# --------------------------------------------------
# Calculate CRE and regression slopes
# --------------------------------------------------

def calculate_CRE(ds, label, skip=SKIP):
    Ts = (ds["tsurf"].squeeze().values.astype(float) - 273.15)
    dT = Ts - Tctrl

    CRE_LW = (ds["trad0"] - ds["traf0"]).squeeze().values.astype(float) - CRE_LW_ctrl
    CRE_SW = (ds["srad0"] - ds["sraf0"]).squeeze().values.astype(float) - CRE_SW_ctrl
    CRE_total = CRE_LW + CRE_SW

    valid = np.isfinite(dT) & np.isfinite(CRE_total) & np.isfinite(CRE_LW) & np.isfinite(CRE_SW)
    dT = dT[valid]
    CRE_total = CRE_total[valid]
    CRE_LW = CRE_LW[valid]
    CRE_SW = CRE_SW[valid]

    dT_fit = dT[skip:]
    total_fit = CRE_total[skip:]
    lw_fit = CRE_LW[skip:]
    sw_fit = CRE_SW[skip:]

    if len(dT_fit) < 3:
        raise ValueError(f"{label}: fewer than three valid points after skipping {skip}.")

    fit_total = linregress(dT_fit, total_fit)
    fit_lw = linregress(dT_fit, lw_fit)
    fit_sw = linregress(dT_fit, sw_fit)

    return {"label": label, "dT": dT, "CRE_total": CRE_total, "CRE_LW": CRE_LW, "CRE_SW": CRE_SW, "dT_fit": dT_fit, "fit_total": fit_total, "fit_lw": fit_lw, "fit_sw": fit_sw}

snow = calculate_CRE(ds_snow, "Snowball")
co2 = calculate_CRE(ds_co2, "Abrupt 16xCO2", skip=0)

# --------------------------------------------------
# Print regression results
# --------------------------------------------------

def print_results(result):
    print(f"\n{result['label'].upper()}")
    print("-" * len(result["label"]))
    print(f"Total CRE: {result['fit_total'].slope:.4f} +/- {result['fit_total'].stderr:.4f} W m-2 K-1")
    print(f"LW CRE:    {result['fit_lw'].slope:.4f} +/- {result['fit_lw'].stderr:.4f} W m-2 K-1")
    print(f"SW CRE:    {result['fit_sw'].slope:.4f} +/- {result['fit_sw'].stderr:.4f} W m-2 K-1")
    print(f"Total CRE R2: {result['fit_total'].rvalue**2:.4f}")
    print(f"LW CRE R2:    {result['fit_lw'].rvalue**2:.4f}")
    print(f"SW CRE R2:    {result['fit_sw'].rvalue**2:.4f}")

print_results(snow)
print_results(co2)

# --------------------------------------------------
# Plot both experiments
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, sharex=True)

experiments = [(snow, axes[0], "Snowball"), (co2, axes[1], "Abrupt 16xCO2")]

i=0
for result, ax, title in experiments:
    xfit = np.linspace(-70, 10, 100)

    ax.scatter(result["dT"], result["CRE_total"], color=COLOR_TOTAL, zorder=3, label=f"{title} total CRE data")
    ax.plot(xfit, result["fit_total"].intercept + result["fit_total"].slope * xfit, color=COLOR_TOTAL, linestyle="--")

    ax.scatter(result["dT"], result["CRE_LW"], color=COLOR_LW, zorder=3, label=f"{title} LW CRE data")
    ax.plot(xfit, result["fit_lw"].intercept + result["fit_lw"].slope * xfit, color=COLOR_LW, linestyle="--")

    ax.scatter(result["dT"], result["CRE_SW"], color=COLOR_SW, zorder=3, label=f"{title} SW CRE data")
    ax.plot(xfit, result["fit_sw"].intercept + result["fit_sw"].slope * xfit, color=COLOR_SW, linestyle="--")

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel(r"Global mean surface temperature change, [$^\circ$C]", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3, linestyle="--")
   
    ax.legend(fontsize=10, loc="best")


axes[0].set_ylabel(r"Cloud radiative effect change, [W m$^{-2}$]", fontsize=12)

fig.suptitle("Cloud radiative effect response to temperature change", fontsize=14)
fig.tight_layout()

savename = output_dir + "gregory_CRE_comparison.png"
fig.savefig(savename, dpi=300, bbox_inches="tight")
plt.show()

print("\nPlot saved to:", savename)

# --------------------------------------------------
# LaTeX table
# --------------------------------------------------

print("\n\nLATEX TABLE")
print("-----------")
print(r"\begin{table}[H]")
print(r"\centering")
print(r"\caption{}")
print(r"\label{tab:cre_feedbacks}")
print(r"\begin{tabular}{lcc}")
print(r"\hline")
print(r"Cloud radiative effect [\si{\watt\per\meter\squared\per\kelvin}] & Snowball & Abrupt $16\times\text{CO}_2$ \\")
print(r"\hline")
print(f"LW CRE & \SI{{{snow['fit_lw'].slope:.3f}}}{{({snow['fit_lw'].stderr:.3f})}}& \SI{{{co2['fit_lw'].slope:.3f}}}{{({co2['fit_lw'].stderr:.3f})}}\\\\")
print(f"SW CRE & \SI{{{snow['fit_sw'].slope:.3f}}}{{({snow['fit_lw'].stderr:.3f})}}& \SI{{{co2['fit_sw'].slope:.3f}}}{{({co2['fit_sw'].stderr:.3f})}}\\\\")
print(f"Total CRE & \SI{{{snow['fit_total'].slope:.3f}}}{{({snow['fit_sw'].stderr:.3f})}}& \SI{{{co2['fit_total'].slope:.3f}}}{{({co2['fit_total'].stderr:.3f})}}\\\\")
print(r"\hline")
print(r"\end{tabular}")
print(r"\vspace{2mm}")
print(r"\end{table}")

# --------------------------------------------------
# Close datasets
# --------------------------------------------------

ds_snow.close()
ds_co2.close()
ds_ctrl.close()

