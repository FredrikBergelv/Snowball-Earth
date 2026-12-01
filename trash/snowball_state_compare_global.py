
#!/usr/bin/env python3
"""
@author: Fredrik Bergelv
"""


import os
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
    "sbe_mpiom_temp-ice_echam-ice-snow_jsbach_snow"
]

plot_titles = [
    r"MPIOM -1.5$^\circ$C pot. temp. everywhere",
    "MPIOM -1.5$^\circ$C pot. temp. & 5m sea ice everywhere",
    "MPIOM -1.5$^\circ$C pot. temp. & 5m sea ice everywhere, \nECHAM 5m sea ice everywhere, JSBACH 95% snow cover"
]

data_dir = "data/"
output_dir = "plots/"

os.makedirs(output_dir, exist_ok=True)

show_YN = False


# --------------------------------------------------
# Create plot
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 5))

ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

for i, (plotdata, title) in enumerate(zip(plotdatas, plot_titles)):

    global_path = data_dir + plotdata + "_echam6_BOT_annual_global_mean.nc"

    ds_global = xr.open_dataset(global_path)

    temperature = ds_global["tsurf"].squeeze() - 273.15
    time = ds_global["time"].values / 1e4
    time = np.round(time,0) + (np.round(time,2)-np.round(time,0)) / 0.12 

    ax.plot(time, temperature.values, color=f"C{i}", label=title)

    if time[-1] < 1859:
        ax.scatter(time[-1], temperature.values[-1], color=f"C{i}", marker="x")   

    print(f"{plotdata}: final temperature {float(temperature.values[-1]):.2f} °C")


# --------------------------------------------------
# Formatting
# --------------------------------------------------

ax.scatter([], [], color="gray", marker="x", label="simulation crashed")     
ax.set_xlabel("Time [yr]", fontsize=12)
ax.set_ylabel(r"Temperature [$^\circ$C]")
ax.set_title("Global mean surface temperature", fontsize=14)
ax.grid(True, alpha=0.3, linestyle="--")

ax.legend(loc="upper right", fontsize=10, framealpha=0.5, bbox_to_anchor=(0.98, 0.50))
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_ylim(-60, 0)

fig.tight_layout()


# --------------------------------------------------
# Save and show
# --------------------------------------------------

fig.savefig(output_dir + "snowball_global_temperature_comparison.png", dpi=300, bbox_inches="tight")

print("Saved:", output_dir + "snowball_global_temperature_comparison.png")

if show_YN:
    plt.show()
else:
    plt.close(fig)

print("All plots completed.")
