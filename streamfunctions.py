#!/usr/bin/env python3
"""
@author: Fredrik Bergelv
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, FixedLocator

# Constants
a = 6.371e6
g = 9.80665

# Font settings
label_fontsize = 12
label_fontweight = "bold"

# Colourbar settings: EDIT THESE VALUES
cbar_min = -100
cbar_max = 100
n_levels = 25

# Pressure axis ticks [hPa]
pressure_ticks = [1000, 900, 800, 700, 600, 500, 400, 300, 200, 100]

# Open the data
ds = xr.open_dataset("data/ATM/ATM_1890-1899_mean.nc")
ds_ctrl = xr.open_dataset("data/ATM/ATM_1850-1869_mean_ctrl.nc")

ps = xr.open_dataset("data/ATM/PS_1890-1899_mean_only.nc")
ps_ctrl = xr.open_dataset("data/ATM/PS_1850-1869_mean_only_ctrl.nc")


def calc_streamfunction(ds, ps_ds):
    v = ds["var132"].isel(time=0)

    # Surface pressure [Pa]
    surface_pressure = ps_ds["var134"].isel(time=0)

    # Mask pressure levels below the surface
    v = v.where(ds["plev"] <= surface_pressure)

    v_zonal = v.mean(dim="lon", skipna=True)
    v_zonal = v_zonal.sortby("plev").sortby("lat")

    lat = v_zonal.lat.values
    plev = v_zonal.plev.values
    v_values = v_zonal.transpose("lat", "plev").values

    integral = np.zeros_like(v_values, dtype=float)

    for k in range(1, len(plev)):
        dp = plev[k] - plev[k - 1]

        valid = np.isfinite(v_values[:, k]) & np.isfinite(v_values[:, k - 1])

        layer = 0.5 * (v_values[:, k] + v_values[:, k - 1]) * dp
        integral[:, k] = integral[:, k - 1] + np.where(valid, layer, 0.0)

    psi = (2 * np.pi * a * np.cos(np.deg2rad(lat))[:, None] / g) * integral

    return lat, plev, psi / 1e9


# Calculate streamfunctions
lat_ctrl, plev_ctrl, psi_ctrl = calc_streamfunction(ds_ctrl, ps_ctrl)
lat_snow, plev_snow, psi_snow = calc_streamfunction(ds, ps)

# Manually defined colour levels
levels = np.linspace(cbar_min, cbar_max, n_levels)

# Create figure
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
fig.subplots_adjust(left=0.09, right=0.87, bottom=0.13, top=0.86)

datasets = [(lat_ctrl, plev_ctrl, psi_ctrl), (lat_snow, plev_snow, psi_snow)]
titles = ["Pi-control atmospheric cells", "Snowball atmospheric cells"]
labels = ["(a)", "(b)"]

for i, ax in enumerate(axes):
    lat, plev, psi = datasets[i]

    lat2d, p2d = np.meshgrid(lat, plev / 100)

    c = ax.contourf(lat2d, p2d, psi.T, levels=levels, cmap="RdBu_r", extend="neither")
    #ax.contour(lat2d, p2d, psi.T, levels=[0], colors="black", linewidths=0.8)

    ax.set_yscale("log")
    ax.set_ylim(1000, 100)
    ax.yaxis.set_major_locator(FixedLocator(pressure_ticks))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_yticklabels([str(p) for p in pressure_ticks])

    ax.set_xlim(-90, 90)

    ax.set_title(titles[i], fontsize=14)
    ax.set_xlabel("Latitude [deg]", fontsize=12)

    if i == 0:
        ax.set_ylabel("Pressure [hPa]", fontsize=12)

    ax.tick_params(axis="both", labelsize=10)

    # Panel label above the plot
    ax.text(0.0, 1.04, labels[i], transform=ax.transAxes, fontsize=label_fontsize, fontweight=label_fontweight, ha="left", va="bottom", clip_on=False)

# Closed colourbar
cbar_ax = fig.add_axes([0.90, 0.15, 0.015, 0.68])
cbar = fig.colorbar(c, cax=cbar_ax, ticks=np.linspace(cbar_min, cbar_max, 5), extend="neither")
cbar.set_label("Meridional mass streamfunction [Sv]", fontsize=12)
cbar.ax.tick_params(labelsize=10)

savename = "plots/" + "atmospheric_streamfunctions.png"

plt.savefig(savename, dpi=300, bbox_inches="tight")

#plt.show()
print("\nSaved:", savename)

