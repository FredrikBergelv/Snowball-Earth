#!/usr/bin/env python3
"""
Plot zonal-mean atmospheric temperature variables
for piControl and Snowball Earth.
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from pathlib import Path
import calendar

# ============================================================
# 1. FILES AND CONSTANTS
# ============================================================

DATA_DIR = Path("data/ATM")
PLOT_DIR = Path("plots")
PLOT_DIR.mkdir(exist_ok=True)

FILES = {
    "Snowball": DATA_DIR / "ATM_1890-1899_monthly.nc",
    "piControl": DATA_DIR / "ATM_1850-1869_monthly_ctrl.nc",
}

T_VAR = "var130"
Q_VAR = "var133"

CP = 1004.0
R = 287.0
P0 = 100000.0

PLOT_TOP = 10000.0
PLOT_BOTTOM = 100000.0

N_LEVELS = 25
COLORMAP = "RdYlBu_r"

# ============================================================
# 2. IDENTIFY COORDINATE DIMENSIONS
# ============================================================

def find_dimension(ds, candidates, axis=None):
    for dim in ds.dims:
        if dim.lower() in candidates:
            return dim
    if axis is not None:
        for dim in ds.dims:
            if dim in ds.coords and ds[dim].attrs.get("axis", "").upper() == axis:
                return dim
    raise ValueError(f"Could not identify dimension. Available: {list(ds.dims)}")

# ============================================================
# 3. DECODE MONTH LENGTHS
# ============================================================

def get_days_in_month(time_values):
    days = []
    for value in time_values:
        date_number = float(value)
        year = int(date_number // 10000)
        month = int((date_number - year * 10000) // 100)
        days.append(calendar.monthrange(year, month)[1])
    return np.asarray(days, dtype=float)

# ============================================================
# 4. CALCULATE TEMPERATURE VARIABLES
# ============================================================

def calculate_temperature_variables(path, experiment):
    print(f"\nProcessing {experiment}...")
    ds = xr.open_dataset(path)

    time_dim = find_dimension(ds, {"time"}, "T")
    lat_dim = find_dimension(ds, {"lat", "latitude"}, "Y")
    lon_dim = find_dimension(ds, {"lon", "longitude"}, "X")
    remaining = [dim for dim in ds[T_VAR].dims if dim not in (time_dim, lat_dim, lon_dim)]

    if len(remaining) != 1:
        raise ValueError(f"Could not identify pressure dimension: {remaining}")

    p_dim = remaining[0]
    pressure = ds[p_dim].values.astype(float)
    if np.nanmax(pressure) < 2000:
        pressure *= 100.0

    order = np.argsort(pressure)
    pressure = pressure[order]
    lat = ds[lat_dim].values.astype(float)

    temperature = ds[T_VAR].transpose(time_dim, p_dim, lat_dim, lon_dim).isel({p_dim: order}).values.astype(np.float64)
    humidity = ds[Q_VAR].transpose(time_dim, p_dim, lat_dim, lon_dim).isel({p_dim: order}).values.astype(np.float64)

    # Dry potential temperature
    p = pressure[None, :, None, None]
    theta = temperature * (P0 / p) ** (R / CP)

    # Virtual temperature
    virtual_temperature = temperature * (1.0 + 0.61 * humidity)

    # Month-length-weighted time mean
    days = get_days_in_month(ds[time_dim].values)
    weights = days / np.sum(days)

    def calculate_zonal_mean(field):
        weighted_field = field * weights[:, None, None, None]
        valid_weights = np.isfinite(field) * weights[:, None, None, None]
        time_mean = np.nansum(weighted_field, axis=0) / np.sum(valid_weights, axis=0)
        return np.nanmean(time_mean, axis=-1)

    theta_zonal = calculate_zonal_mean(theta)
    virtual_zonal = calculate_zonal_mean(virtual_temperature)
    temperature_zonal = calculate_zonal_mean(temperature)

    lat_order = np.argsort(lat)
    lat = lat[lat_order]

    theta_zonal = theta_zonal[:, lat_order]
    virtual_zonal = virtual_zonal[:, lat_order]
    temperature_zonal = temperature_zonal[:, lat_order]

    ds.close()

    print(f"  Timesteps: {len(days)}")
    print(f"  Latitude points: {len(lat)}")
    print(f"  Potential temperature: {np.nanmin(theta_zonal):.1f}–{np.nanmax(theta_zonal):.1f} K")
    print(f"  Virtual temperature: {np.nanmin(virtual_zonal):.1f}–{np.nanmax(virtual_zonal):.1f} K")
    print(f"  Actual temperature: {np.nanmin(temperature_zonal):.1f}–{np.nanmax(temperature_zonal):.1f} K")

    return {
        "latitude": lat,
        "pressure": pressure,
        "theta": theta_zonal,
        "virtual_temperature": virtual_zonal,
        "temperature": temperature_zonal,
    }

# ============================================================
# 5. PROCESS BOTH EXPERIMENTS
# ============================================================

results = {}
for experiment, path in FILES.items():
    results[experiment] = calculate_temperature_variables(path, experiment)

# ============================================================
# 6. PLOTTING FUNCTION
# ============================================================

def plot_temperature_variable(variable, title, colorbar_label, filename, fixed_vmax=None):
    all_values = np.concatenate([results["piControl"][variable].ravel(), results["Snowball"][variable].ravel()])
    vmin = np.nanmin(all_values)
    vmax = fixed_vmax if fixed_vmax is not None else np.nanmax(all_values)
    levels = np.linspace(vmin, vmax, N_LEVELS)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.87, bottom=0.13, top=0.86, wspace=0.12)

    experiments = [("piControl", f"Pi-control atmospheric {title.lower()}"), ("Snowball", f"Snowball atmospheric {title.lower()}")]
    labels = ["(a)", "(b)"]
    contour = None

    for i, ax in enumerate(axes):
        experiment, panel_title = experiments[i]
        lat = results[experiment]["latitude"]
        pressure = results[experiment]["pressure"]
        field = results[experiment][variable]

        contour = ax.contourf(lat, pressure, field, levels=levels, cmap=COLORMAP, extend="both")
        line_contours = ax.contour(lat, pressure, field, levels=levels, colors="black", linewidths=0.45, alpha=0.5)
        ax.clabel(line_contours, inline=True, fontsize=7, fmt="%.0f")

        ax.set_xlim(-90, 90)
        ax.set_ylim(PLOT_BOTTOM, PLOT_TOP)
        ax.set_yscale("log")
        ax.set_title(panel_title, fontsize=13)
        ax.set_xlabel("Latitude [deg]", fontsize=12)
        ax.set_xticks(np.arange(-90, 91, 30))
        ax.set_yticks(np.arange(10000, 100001, 10000))
        ax.set_yticklabels([str(int(p / 100)) for p in np.arange(10000, 100001, 10000)])
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.tick_params(axis="both", labelsize=10)
        ax.text(0.0, 1.04, labels[i], transform=ax.transAxes, fontsize=14, fontweight="bold", ha="left", va="bottom", clip_on=False)

    axes[0].set_ylabel("Pressure [hPa]", fontsize=12)

    cbar_ax = fig.add_axes([0.90, 0.15, 0.018, 0.70])
    cbar = fig.colorbar(contour, cax=cbar_ax)
    cbar.set_label(colorbar_label, fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    savename = PLOT_DIR / filename
    plt.savefig(savename, dpi=300, bbox_inches="tight")
    plt.show()
    print("\nSaved:", savename)

# ============================================================
# 7. PLOT ALL THREE VARIABLES
# ============================================================

plot_temperature_variable("theta", "Potential temperature", "Potential temperature [K]", "atmospheric_potential_temperature.png", fixed_vmax=400)

plot_temperature_variable("virtual_temperature", "Virtual temperature", "Virtual temperature [K]", "atmospheric_virtual_temperature.png")

plot_temperature_variable("temperature", "Temperature", "Temperature [K]", "atmospheric_temperature.png")
