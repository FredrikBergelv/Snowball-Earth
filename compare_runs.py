#!/usr/bin/env python3
"""
@author: Fredrik Bergelv
"""


import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

# --------------------------------------------------
# Settings
# --------------------------------------------------

plotdatas = [
    "sbe_ocean_15_temp",
    "sbe_ocean_temp_and_ice",
    "sbe_mpiom_temp-ice_echam-ice",
    "sbe_mpiom_temp-ice_echam-ice-snow_jsbach_snow",
]

plot_titles = [
    r"MPIOM -1.5$^\circ$C pot. temp. everywhere",
    "MPIOM -1.5$^\circ$C pot. temp. & 5m sea ice everywhere",
    "MPIOM -1.5$^\circ$C pot. temp. & 5m sea ice everywhere, \nECHAM & JSBACH 5m sea ice everywhere",
    "MPIOM -1.5$^\circ$C pot. temp. & 5m sea ice everywhere, \nECHAM & JSBACH 5m sea ice everywhere, JSBACH 95% snow cover"
]

data_dir = "data/"
output_dir = "plots/"
ctrl_file = data_dir + "piControl-CR-course_echam6_BOT_20yr_global_mean.nc"

# Runs shorter than this (in years) are treated as crashed
crash_limit = 45

# Arrow text offsets (in points) for the crash annotations, cycled so labels do not overlap
crash_offsets = [(30, 35), (30, -45), (-95, 35), (-95, -45)]

show_YN = False


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def style_axes(ax):
    # Make sure x=0 and y=0 are inside the visible range so the axes can sit there
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    ax.set_xlim(min(xmin, 0), max(xmax, 0))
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

    # Axis labels outside the panel, y-label on the right
    ax.xaxis.set_label_coords(0.5, -0.08)
    ax.yaxis.set_label_position("right")
    ax.yaxis.set_label_coords(1.02, 0.5)


# --------------------------------------------------
# Control reference
# --------------------------------------------------

ds_ctrl = xr.open_dataset(ctrl_file)

Tctrl = float(ds_ctrl["tsurf"].squeeze() - 273.15)
Nctrl = float((ds_ctrl["trad0"] + ds_ctrl["srad0"]).squeeze())

ds_ctrl.close()


# --------------------------------------------------
# Create plot
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 5))

all_dT = []
all_dN = []
crash_count = 0

for i, (plotdata, title) in enumerate(zip(plotdatas, plot_titles)):

    global_path = data_dir + plotdata + "_echam6_BOT_annual_global_mean.nc"

    ds_global = xr.open_dataset(global_path)

    temperature = ds_global["tsurf"].squeeze() - 273.15
    time = ds_global["time"].values / 1e4
    time = (np.round(time,0) + (np.round(time,2)-np.round(time,0)) / 0.12) -1850

    N = (ds_global["trad0"] + ds_global["srad0"]).values.squeeze()

    dT = np.atleast_1d(temperature.values - Tctrl)
    dN = np.atleast_1d(N - Nctrl)
    time = np.atleast_1d(time)

    all_dT.append(dT)
    all_dN.append(dN)

    color = f"C{len(plotdatas)-i-1}"

    ax.plot(dT, dN, color=color, label=title, zorder=3)

    # Crashed run: marker, arrow and text with the crash year
    if time[-1] < crash_limit:
        crash_year = int(np.round(time[-1]))

        ax.scatter(dT[-1], dN[-1], color=color, marker="x", zorder=5)

        offset = crash_offsets[crash_count % len(crash_offsets)]
        crash_count += 1

        position= (dT[-1], dN[-1])
        if i==0:
            position= (dT[-1]+1, dN[-1])
        if i==1:
            position= (dT[-1]+1, dN[-1]-1)
        if i==2:
            position= (dT[-1]-0.5, dN[-1]+1.5)

        ax.annotate(
            f"Crashed at year {crash_year}",
            xy=position,
            xytext=offset,
            textcoords="offset points",
            fontsize=10,
            color=color,
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="->", color=color, linewidth=0.8, linestyle="--"),
            zorder=6,
        )

    print(f"{plotdata}: dT range [{np.nanmin(dT):.1f}, {np.nanmax(dT):.1f}], dN range [{np.nanmin(dN):.1f}, {np.nanmax(dN):.1f}], n = {len(dT)}, last year = {time[-1]:.1f}")

    ds_global.close()


# --------------------------------------------------
# Formatting
# --------------------------------------------------

all_dT = np.concatenate(all_dT)
all_dN = np.concatenate(all_dN)

ax.scatter([], [], color="gray", marker="x", label="simulation crashed")

ax.set_xlabel(r"Global mean surface temperature change [$^\circ$C]", fontsize=12)
ax.set_ylabel(r"Radiation imbalance change [W m$^{-2}$]", fontsize=12)
ax.set_title("Gregory Plot for Different Initial Conditions", fontsize=14)

style_axes(ax)

# Extra room (as a fraction of the data range) so the legend fits inside the plot
xrange_ = np.nanmax(all_dT) - np.nanmin(all_dT)
yrange_ = np.nanmax(all_dN) - np.nanmin(all_dN)

x_extra = 0.1   # more room on the left (fraction of the x data range)
y_extra = 0.8   # more room below the data (fraction of the y data range)

ax.set_xlim(np.nanmin(all_dT) - x_extra * xrange_, max(np.nanmax(all_dT), 0) + 0.05 * xrange_)
ax.set_ylim(np.nanmin(all_dN) - y_extra * yrange_, max(np.nanmax(all_dN), 0) + 0.05 * yrange_)

style_axes(ax)

legend = ax.legend(loc="lower left", fontsize=10, framealpha=0.5)
legend.get_frame().set_facecolor('whitesmoke')

fig.tight_layout()


# --------------------------------------------------
# Save and show
# --------------------------------------------------

savename = "gregory_runs_CLEAR"
fig.savefig(output_dir + savename + ".png", dpi=300, bbox_inches="tight")

print("Saved:", output_dir + savename + ".png")

if show_YN:
    plt.show()
else:
    plt.close(fig)

print("All plots completed.")
