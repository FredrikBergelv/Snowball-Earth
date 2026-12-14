#!/usr/bin/env python3
"""
Plot zonal-mean atmospheric dry potential temperature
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

CP = 1004.0       # Specific heat capacity of dry air [J kg-1 K-1]
R = 287.0         # Gas constant for dry air [J kg-1 K-1]
P0 = 100000.0     # Reference pressure [Pa]

# Plot settings
PLOT_TOP = 10000.0       # 100 hPa in Pa
PLOT_BOTTOM = 100000.0   # 1000 hPa in Pa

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
            if dim in ds.coords:
                if ds[dim].attrs.get("axis", "").upper() == axis:
                    return dim

    raise ValueError(
        f"Could not identify dimension. Available: {list(ds.dims)}"
    )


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
# 4. CALCULATE POTENTIAL TEMPERATURE
# ============================================================

def calculate_potential_temperature(path, experiment):

    print(f"\nProcessing {experiment}...")

    ds = xr.open_dataset(path)

    # --------------------------------------------------------
    # Identify dimensions
    # --------------------------------------------------------

    time_dim = find_dimension(ds, {"time"}, "T")
    lat_dim = find_dimension(ds, {"lat", "latitude"}, "Y")
    lon_dim = find_dimension(ds, {"lon", "longitude"}, "X")

    remaining = [
        dim for dim in ds[T_VAR].dims
        if dim not in (time_dim, lat_dim, lon_dim)
    ]

    if len(remaining) != 1:
        raise ValueError(
            f"Could not identify pressure dimension: {remaining}"
        )

    p_dim = remaining[0]

    # --------------------------------------------------------
    # Pressure levels
    # --------------------------------------------------------

    pressure = ds[p_dim].values.astype(float)

    # Convert hPa to Pa if necessary
    if np.nanmax(pressure) < 2000:
        pressure *= 100.0

    # Sort pressure from low to high
    order = np.argsort(pressure)
    pressure = pressure[order]

    lat = ds[lat_dim].values.astype(float)

    # --------------------------------------------------------
    # Read temperature
    # --------------------------------------------------------

    temperature = (
        ds[T_VAR]
        .transpose(time_dim, p_dim, lat_dim, lon_dim)
        .isel({p_dim: order})
        .values.astype(np.float64)
    )

    # --------------------------------------------------------
    # Calculate dry potential temperature
    #
    # theta = T * (p0 / p) ** (R / Cp)
    # --------------------------------------------------------

    p = pressure[None, :, None, None]

    theta = temperature * (P0 / p) ** (R / CP)

    # --------------------------------------------------------
    # Calculate month-length-weighted time mean
    # --------------------------------------------------------

    days = get_days_in_month(ds[time_dim].values)
    weights = days / np.sum(days)

    weighted_theta = theta * weights[:, None, None, None]

    valid_weights = (
        np.isfinite(theta) * weights[:, None, None, None]
    )

    theta_time_mean = (
        np.nansum(weighted_theta, axis=0)
        / np.sum(valid_weights, axis=0)
    )

    # --------------------------------------------------------
    # Calculate zonal mean
    # --------------------------------------------------------

    theta_zonal_mean = np.nanmean(theta_time_mean, axis=-1)

    # Sort latitude from south to north
    lat_order = np.argsort(lat)

    lat = lat[lat_order]
    theta_zonal_mean = theta_zonal_mean[:, lat_order]

    ds.close()

    print(f"  Timesteps: {len(days)}")
    print(f"  Latitude points: {len(lat)}")
    print(
        f"  Potential temperature range: "
        f"{np.nanmin(theta_zonal_mean):.1f}–"
        f"{np.nanmax(theta_zonal_mean):.1f} K"
    )

    return {
        "latitude": lat,
        "pressure": pressure,
        "theta": theta_zonal_mean,
    }


# ============================================================
# 5. PROCESS BOTH EXPERIMENTS
# ============================================================

results = {}

for experiment, path in FILES.items():

    results[experiment] = calculate_potential_temperature(
        path,
        experiment
    )


# ============================================================
# 6. COMMON COLOUR SCALE
# ============================================================

all_theta = np.concatenate([
    results["piControl"]["theta"].ravel(),
    results["Snowball"]["theta"].ravel()
])

vmin = np.nanmin(all_theta)
vmax = np.nanmax(all_theta)
vmax = 400
levels = np.linspace(vmin, vmax, N_LEVELS)


# ============================================================
# 7. PLOT POTENTIAL TEMPERATURE
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5),
    sharey=True
)

# Leave room on the right for the shared colourbar
fig.subplots_adjust(
    left=0.09,
    right=0.87,
    bottom=0.13,
    top=0.86,
    wspace=0.12
)

experiments = [
    ("piControl", "Pi-control atmospheric potential temperature"),
    ("Snowball", "Snowball atmospheric potential temperature")
]

labels = ["(a)", "(b)"]

contour = None

for i, ax in enumerate(axes):

    experiment, title = experiments[i]

    lat = results[experiment]["latitude"]
    pressure = results[experiment]["pressure"]
    theta = results[experiment]["theta"]

    # Filled contours
    contour = ax.contourf(
        lat,
        pressure,
        theta,
        levels=levels,
        cmap=COLORMAP,
        extend="both"
    )

    # Black contour lines
    line_contours = ax.contour(
        lat,
        pressure,
        theta,
        levels=levels,
        colors="black",
        linewidths=0.45,
        alpha=0.5
    )

    ax.clabel(
        line_contours,
        inline=True,
        fontsize=7,
        fmt="%.0f"
    )

    # Axis settings
    ax.set_xlim(-90, 90)

    # Show 100 hPa at the top and 1000 hPa at the bottom
    ax.set_ylim(PLOT_BOTTOM, PLOT_TOP)

    ax.set_yscale("log")

    ax.set_title(title, fontsize=13)

    ax.set_xlabel("Latitude [deg]", fontsize=12)

    ax.set_xticks(np.arange(-90, 91, 30))

    ax.set_yticks([
        10000,
        20000,
        30000,
        40000,
        50000,
        60000,
        70000,
        80000,
        90000,
        100000
    ])

    ax.set_yticklabels([
        "100",
        "200",
        "300",
        "400",
        "500",
        "600",
        "700",
        "800",
        "900",
        "1000"
    ])

    ax.grid(
        True,
        alpha=0.3,
        linestyle="--"
    )

    ax.tick_params(
        axis="both",
        labelsize=10
    )

    # Panel label
    ax.text(
        0.0,
        1.04,
        labels[i],
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False
    )


axes[0].set_ylabel("Pressure [hPa]", fontsize=12)


# ============================================================
# 8. SHARED COLOURBAR OUTSIDE THE PANELS
# ============================================================

cbar_ax = fig.add_axes([0.90, 0.15, 0.018, 0.70])

cbar = fig.colorbar(
    contour,
    cax=cbar_ax
)

cbar.set_label(
    "Potential temperature [K]",
    fontsize=12
)

cbar.ax.tick_params(labelsize=10)


# ============================================================
# 9. SAVE FIGURE
# ============================================================

savename = PLOT_DIR / "atmospheric_potential_temperature.png"

plt.savefig(
    savename,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSaved:", savename)
