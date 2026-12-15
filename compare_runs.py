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
    "MPIOM -1.5$^\circ$C pot. temp. & 5m sea ice everywhere, \nECHAM 5m sea ice everywhere",
    "MPIOM -1.5$^\circ$C pot. temp. & 5m sea ice everywhere, \nECHAM 5m sea ice everywhere, JSBACH 95% snow cover"
]

data_dir = "data/"
output_dir = "plots/"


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

    # Ticks and tick labels on the left and bottom
    ax.yaxis.set_ticks_position("left")
    ax.xaxis.set_ticks_position("bottom")

    # No grid
    ax.grid(False)

    # Axis labels outside the panel, y-label on the left
    ax.xaxis.set_label_coords(0.5, -0.08)
    ax.yaxis.set_label_position("left")
    ax.yaxis.set_label_coords(-0.08, 0.5)


# --------------------------------------------------
# Create plot
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 5))

for i, (plotdata, title) in enumerate(zip(plotdatas, plot_titles)):

    global_path = data_dir + plotdata + "_echam6_BOT_annual_global_mean.nc"

    ds_global = xr.open_dataset(global_path)

    temperature = ds_global["tsurf"].squeeze() - 273.15
    time = ds_global["time"].values / 1e4
    time = (np.round(time,0) + (np.round(time,2)-np.round(time,0)) / 0.12) -1850

    ax.plot(time, temperature.values, color=f"C{len(plotdatas)-i-1}", label=title, zorder=3)

    if time[-1] < 45:
        ax.scatter(time[-1], temperature.values[-1], color=f"C{len(plotdatas)-i-1}", marker="x", zorder=4)

    print(f"{plotdata}: final temperature {float(temperature.values[-1]):.2f} °C")


# --------------------------------------------------
# Formatting
# --------------------------------------------------

ax.scatter([], [], color="gray", marker="x", label="simulation crashed")
ax.set_xlabel("Run length [yr]", fontsize=12)
ax.set_ylabel(r"Global mean surface temperature [$^\circ$C]", fontsize=12)
ax.set_title("Snowball Evolution for Different Initial Conditions", fontsize=14)

legend = ax.legend(loc="center right", fontsize=10, framealpha=0.5, bbox_to_anchor=(0.98, 0.50))
legend.get_frame().set_facecolor('whitesmoke')
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_ylim(-65, 0)

style_axes(ax)

fig.tight_layout()


# --------------------------------------------------
# Save and show
# --------------------------------------------------

savename = "compare_runs_CLEAR"
fig.savefig(output_dir + savename + ".png", dpi=300, bbox_inches="tight")

print("Saved:", output_dir + savename + ".png")

if show_YN:
    plt.show()
else:
    plt.close(fig)

print("All plots completed.")
