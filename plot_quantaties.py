
#!/usr/bin/env python3
"""
@author: Fredrik Bergelv
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

# Files
snow_file = "data/sbe_mpiom_temp-ice_echam-ice-snow_jsbach_snow_echam6_BOT_annual_global_mean_LONG.nc"
co2_file = "data/abrupt16xCO2_echam6_BOT_annual_global_mean.nc"
ctrl_file = "data/piControl-CR-course_echam6_BOT_20yr_global_mean.nc"

ds = xr.open_dataset(snow_file)


variables = ["albedo", "aclcov", "qvi", "xlvi", "tsurf", "seaice", "siced", "sn", "sni", "precip", "evap", "ahfs", "ahfl"]

def plot_mean_quantity(ds, variable, ax, color):
    data = ds[variable]
    if "lat" in data.dims:
        weights = np.cos(np.deg2rad(ds["lat"]))
        data = data.weighted(weights).mean(dim="lat")
    other_dims = [dim for dim in data.dims if dim != "time"]
    if other_dims:
        data = data.mean(dim=other_dims)
    years = np.arange(1, data.sizes["time"] + 1)
    ax.plot(years, data.values, color=color, linewidth=1.6)
    description = ds[variable].attrs.get("long_name", variable)
    units = ds[variable].attrs.get("units", "units not specified")
    ax.set_title(description, fontsize=10)
    ax.set_ylabel(f"[{units}]")
    ax.set_xlabel("Run year")
    ax.grid(True, alpha=0.3)

all_plot, axes = plt.subplots(6, 3, figsize=(17, 19), sharex=True)
axes = axes.flatten()

for i, variable in enumerate(variables):
    plot_mean_quantity(ds, variable, axes[i], f"C{i % 10}")

for i in range(len(variables), len(axes)):
    axes[i].set_visible(False)

all_plot.suptitle("Snowball Earth: annual global-mean diagnostics", fontsize=16)
plt.savefig("plots/all_plot.png", dpi=300, bbox_inches="tight")
plt.show()
