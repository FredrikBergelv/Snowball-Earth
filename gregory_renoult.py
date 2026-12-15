#!/usr/bin/env python3
"""
@author: Fredrik Bergelv
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import os

from matplotlib.lines import Line2D


# --------------------------------------------------
# Settings
# --------------------------------------------------

data_dir = "data/"
renoult_dir = "data/renoult2023/"
output_dir = "plots/"

os.makedirs(output_dir, exist_ok=True)

plotdata = "sbe_mpiom_temp-ice_echam-ice-snow_jsbach_snow_echam6_BOT"


co2_levels = [8, 16, 32, 64, 128, 256, 512, 1024]

abruptCO2_levels = [2]


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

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
    ax.yaxis.set_label_position("right")
    ax.yaxis.set_label_coords(1.02, 0.5)


# --------------------------------------------------
# Open your simulation data and control
# --------------------------------------------------

global_data_path = (data_dir + plotdata + "_annual_global_mean.nc")

ds_global = xr.open_dataset(global_data_path)

ds_ctrl = xr.open_dataset("data/piControl-CR-course_echam6_BOT_20yr_global_mean.nc")



# --------------------------------------------------
# Control reference
# --------------------------------------------------

Tctrl = float(ds_ctrl["tsurf"].squeeze() - 273.15)

Nctrl = float((ds_ctrl["trad0"] + ds_ctrl["srad0"]).squeeze())


# --------------------------------------------------
# Your simulation
# --------------------------------------------------

global_temperature = (ds_global["tsurf"].squeeze() - 273.15).values

Ndata = (ds_global["trad0"] + ds_global["srad0"]).values.squeeze()

dT_own = global_temperature - Tctrl
dN_own = Ndata - Nctrl



# --------------------------------------------------
# Gregory plot
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 5))

# --------------------------------------------------
# MY simulation
# --------------------------------------------------
#MPIOM -1.5$^\circ$C pot. temp. & 5m sea ice, \nECHAM 5m sea ice, \nJSBACH 95% snow cover
ax.plot(dT_own, dN_own, color="C0", label="Snowball Earth initial conditions", linewidth=2.0, zorder=4)
ax.scatter(dT_own, dN_own, color="C0", zorder=5)

slope2, intercept2 = np.polyfit(dT_own[2:], dN_own[2:], 1)

T_infty = -intercept2/slope2

xfit = np.linspace(T_infty, max(dT_own), 100)
ax.plot(xfit, slope2 * xfit + intercept2, color="darkblue", linestyle="--", label="Linear fit (neglecting first 2 points)", zorder=5)



# --------------------------------------------------
# Renoult et al. (2023)
# --------------------------------------------------

all_dT = [dT_own]
all_dN = [dN_own]

for i, co2 in enumerate(co2_levels):

    filename = f"{renoult_dir}1_l_{co2}xCO2.nc"

    print("Reading:", filename)

    ds = xr.open_dataset(filename)

    # Surface temperature anomaly
    T = (ds["tsurf"].mean(dim=("lat", "lon")) - 273.15).values

    dT = T - Tctrl

    # Net TOA radiation anomaly
    N = (ds["trad0"] + ds["srad0"]).mean(dim=("lat", "lon")).values

    dN = N - Nctrl

    # Save values for plot limits
    all_dT.append(dT)
    all_dN.append(dN)

    # Plot each CO2 experiment
    
    if i >= 0:
        i=i+len(abruptCO2_levels)+1

    ax.plot(dT, dN, c=f"C{i}", label=f"{co2}x CO$_2$", alpha=0.6, zorder=3)

    ds.close()

for i, co2 in enumerate(abruptCO2_levels):

    filename = data_dir + f"abrupt{co2}xCO2_echam6_BOT_annual_global_mean.nc"

    print("Reading:", filename)

    ds = xr.open_dataset(filename)

    # Surface temperature anomaly
    T = (ds["tsurf"].mean(dim=("lat", "lon")) - 273.15).values

    dT = T - Tctrl

    # Net TOA radiation anomaly
    N = (ds["trad0"] + ds["srad0"]).mean(dim=("lat", "lon")).values

    dN = N - Nctrl

    # Save values for plot limits
    all_dT.append(dT)
    all_dN.append(dN)

    # Plot each CO2 experiment
    
    if i >= 0:
        i=i+1

    ax.plot(dT, dN, c=f"C{i}", label=f"{co2}x CO$_2$ ", alpha=0.6, zorder=4)

    ds.close()


# --------------------------------------------------
# Axes and formatting
# --------------------------------------------------

all_dT = np.concatenate(all_dT)
all_dN = np.concatenate(all_dN)

ax.set_xlim(-90, 5)#np.nanmax(all_dT) + 1 )

ax.set_ylim(np.nanmin(all_dN) - 1, 5)#  np.nanmax(all_dN) + 1 )

ax.set_xlabel(r"Global mean surface temperature change [$^\circ$C]", fontsize=12)

ax.set_ylabel(r"Radiation imbalance change [W m$^{-2}$]", fontsize=12)

ax.set_title("Gregory Plot: TOA Radiative Response", fontsize=14)

style_axes(ax)

#ax.legend(fontsize=8    , loc="lower right")
#ax.legend(fontsize=10, loc="center left", bbox_to_anchor=(1.02, 0.5))


handles, labels = ax.get_legend_handles_labels()

legend_elements = [Line2D([], [], color="none", label=r"$\bf{This\ study}$")]

for handle, label in zip(handles, labels):
    if not label.endswith("CO$_2$"):
        if label.endswith(" "):
            legend_elements.append(Line2D([], [], color=handle.get_color(), label=label, alpha=0.6))
        else : 
            legend_elements.append(handle)

legend_elements.append(Line2D([], [], color="none", label=r"$\bf{Renoult\ et\ al.\ (2023)}$"))

for handle, label in zip(handles, labels):
    if label.endswith("CO$_2$"):
        legend_elements.append(Line2D([], [], color=handle.get_color(), label="1/" + label, alpha=0.6))



legend = ax.legend(handles=legend_elements, fontsize=10, loc="center left", bbox_to_anchor=(1.07, 0.5), frameon=True)
legend.get_frame().set_facecolor('whitesmoke')

plt.tight_layout()
# --------------------------------------------------
# Save figure
# --------------------------------------------------

savename = output_dir + "gregory_renoult_CLEAR.png"

plt.savefig(savename, dpi=300, bbox_inches="tight")

#plt.show()
print("\nSaved:", savename)

# --------------------------------------------------
# Close datasets
# --------------------------------------------------

ds_global.close()
ds_ctrl.close()
