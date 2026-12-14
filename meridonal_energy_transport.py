
#!/usr/bin/env python3
"""
Atmospheric meridional energy transport from monthly ECHAM output.
@author: Fredrik Bergelv
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. FILES AND CONSTANTS
# ============================================================

DATA_DIR = Path("data/ATM")
PLOT_DIR = Path("plots")
PLOT_DIR.mkdir(exist_ok=True)

FILES = {
    "Snowball": {
        "atm": DATA_DIR / "ATM_1890-1899_monthly.nc",
        "ps": DATA_DIR / "PS_1890-1899_monthly.nc",
    },
    "piControl": {
        "atm": DATA_DIR / "ATM_1850-1869_monthly_ctrl.nc",
        "ps": DATA_DIR / "PS_1850-1869_monthly_ctrl.nc",
    },
}

CP = 1004.0
LV = 2.5e6
G = 9.82
A = 6.371e6

# Reference enthalpy, included in the sensible component
H_REF = CP * (273.15)*0

T_VAR = "var130"
U_VAR = "var131"
V_VAR = "var132"
Q_VAR = "var133"
PHI_VAR = "var156"
PS_VAR = "var134"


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


def get_dimensions(ds, variable):

    dims = list(ds[variable].dims)

    time_dim = find_dimension(ds, {"time"}, "T")
    lat_dim = find_dimension(ds, {"lat", "latitude"}, "Y")
    lon_dim = find_dimension(ds, {"lon", "longitude"}, "X")

    remaining = [
        dim for dim in dims
        if dim not in (time_dim, lat_dim, lon_dim)
    ]

    if len(remaining) != 1:
        raise ValueError(
            f"Could not identify pressure dimension: {remaining}"
        )

    return time_dim, remaining[0], lat_dim, lon_dim


# ============================================================
# 3. CALCULATE ENERGY TRANSPORT
# ============================================================

def calculate_transport(atm_file, ps_file, experiment):

    print(f"\nProcessing {experiment}...")

    atm = xr.open_dataset(atm_file)
    ps_ds = xr.open_dataset(ps_file)

    time_dim, p_dim, lat_dim, lon_dim = get_dimensions(atm, T_VAR)

    # --------------------------------------------------------
    # Pressure levels
    # --------------------------------------------------------

    pressure = atm[p_dim].values.astype(float)

    if np.nanmax(pressure) < 2000:
        pressure *= 100.0

    order = np.argsort(pressure)
    pressure = pressure[order]

    lat = atm[lat_dim].values.astype(float)

    # --------------------------------------------------------
    # Read atmospheric variables
    # --------------------------------------------------------

    def read_atm_variable(name):
        return (
            atm[name]
            .transpose(time_dim, p_dim, lat_dim, lon_dim)
            .isel({p_dim: order})
            .values.astype(np.float64)
        )

    T = read_atm_variable(T_VAR)
    v = read_atm_variable(V_VAR)
    q = read_atm_variable(Q_VAR)
    geopotential_height = read_atm_variable(PHI_VAR)

    # var156 is geopotential height in metres.
    # Convert to geopotential energy per unit mass (J/kg).
    geopotential = G * geopotential_height

    # --------------------------------------------------------
    # Specific energy components
    # --------------------------------------------------------

    h_sensible = CP * T - H_REF
    h_latent = LV * q
    h_geopotential = geopotential

    h_total = (
        h_sensible
        + h_latent
        + h_geopotential
    )

    # Calculate monthly meridional energy fluxes BEFORE averaging.
    # This retains the covariance between monthly wind and energy.

    components = {
        "Sensible": v * h_sensible,
        "Latent": v * h_latent,
        "Geopotential": v * h_geopotential,
        "Total": v * h_total,
    }

    # --------------------------------------------------------
    # Read surface pressure
    # --------------------------------------------------------

    ps_time_dim = find_dimension(ps_ds, {"time"}, "T")
    ps_lat_dim = find_dimension(ps_ds, {"lat", "latitude"}, "Y")
    ps_lon_dim = find_dimension(ps_ds, {"lon", "longitude"}, "X")

    ps = (
        ps_ds[PS_VAR]
        .transpose(ps_time_dim, ps_lat_dim, ps_lon_dim)
        .values.astype(np.float64)
    )

    print("\nSurface pressure range [hPa]:")
    print(np.nanmin(ps) / 100, np.nanmax(ps) / 100)

    print("Lowest model pressure [hPa]:")
    print(pressure[-1] / 100)

    print("Fraction of grid cells with ps > lowest model level:")
    print(np.mean(ps > pressure[-1]))

    if v.shape[0] != ps.shape[0]:
        raise ValueError("ATM and PS time dimensions do not match.")

    if v.shape[2:] != ps.shape[1:]:
        raise ValueError("ATM and PS horizontal grids do not match.")

    # --------------------------------------------------------
    # Vertical integration, stopping at the local surface
    # and the lowest available model pressure level (1000 hPa)
    # --------------------------------------------------------

    p_top = pressure[:-1][None, :, None, None]
    p_bottom = pressure[1:][None, :, None, None]

    dp_full = p_bottom - p_top

    dp_eff = np.clip(
        ps[:, None, :, :] - p_top,
        0,
        dp_full
    )

    fraction = dp_eff / dp_full

    def integrate_component(flux):

        # Integrate between model pressure levels
        component_bottom = (
            flux[:, :-1, :, :]
            + (
                flux[:, 1:, :, :]
                - flux[:, :-1, :, :]
            ) * fraction
        )

        layer = (
            0.5 * (
                flux[:, :-1, :, :]
                + component_bottom
            ) * dp_eff
        )

        valid = (
            np.isfinite(flux[:, :-1, :, :])
            & np.isfinite(flux[:, 1:, :, :])
        )

        layer = np.where(valid, layer, 0.0)

        return np.sum(layer, axis=1)

    column_components = {
        name: integrate_component(flux)
        for name, flux in components.items()
    }

    # --------------------------------------------------------
    # Vertically integrated meridional mass transport
    # --------------------------------------------------------

    v_bottom = (
        v[:, :-1, :, :]
        + (v[:, 1:, :, :] - v[:, :-1, :, :]) * fraction
    )

    v_layer = (
        0.5 * (v[:, :-1, :, :] + v_bottom) * dp_eff
    )

    valid_v = (
        np.isfinite(v[:, :-1, :, :])
        & np.isfinite(v[:, 1:, :, :])
    )

    v_layer = np.where(valid_v, v_layer, 0.0)

    column_mass = np.sum(v_layer, axis=1)

    # --------------------------------------------------------
    # Zonal means
    # --------------------------------------------------------

    zonal_components = {
        name: np.mean(column, axis=-1)
        for name, column in column_components.items()
    }

    zonal_mass = np.mean(column_mass, axis=-1)

    # --------------------------------------------------------
    # Time weighting by days in each month
    # --------------------------------------------------------

    time_values = atm[time_dim].values
    year_month = np.floor(time_values / 100).astype(int)

    years = year_month // 100
    months = year_month % 100

    days_in_month = np.array([
        31, 28, 31, 30, 31, 30,
        31, 31, 30, 31, 30, 31
    ])

    days = np.array([
        29 if (
            m == 2
            and y % 4 == 0
            and (y % 100 != 0 or y % 400 == 0)
        )
        else days_in_month[m - 1]
        for y, m in zip(years, months)
    ], dtype=float)

    weights = days / np.sum(days)

    mean_components = {
        name: np.average(zonal, axis=0, weights=weights)
        for name, zonal in zonal_components.items()
    }

    mean_mass = np.average(
        zonal_mass,
        axis=0,
        weights=weights
    )

    print(
        "Mean vertically integrated meridional mass flux:",
        np.nanmean(mean_mass),
        "Pa m/s"
    )
    print(
        "Mean absolute vertically integrated mass flux:",
        np.nanmean(np.abs(mean_mass)),
        "Pa m/s"
    )

    # --------------------------------------------------------
    # Convert to meridional transport (PW)
    # --------------------------------------------------------

    coslat = np.cos(np.deg2rad(lat))
    transport_factor = 2.0 * np.pi * A * coslat / G

    transport_components = {
        name: transport_factor * mean / 1e15
        for name, mean in mean_components.items()
    }

    mass_transport = transport_factor * mean_mass

    # --------------------------------------------------------
    # Mass transport diagnostics
    # --------------------------------------------------------

    print("\nMass transport diagnostics:")
    print(f"Maximum: {np.nanmax(mass_transport):.3e} kg/s")
    print(f"Minimum: {np.nanmin(mass_transport):.3e} kg/s")
    print(
        f"Maximum absolute: "
        f"{np.nanmax(np.abs(mass_transport)):.3e} kg/s"
    )

    for target_lat in [90, 60, 30, 0, -30, -60, -90]:
        idx = np.argmin(np.abs(lat - target_lat))
        print(
            f"{lat[idx]:6.1f}°: "
            f"{mass_transport[idx]:.3e} kg/s"
        )

    # Raw transport diagnostic, before reference correction
    raw_transport = (
        transport_components["Total"]
        + H_REF * mass_transport / 1e15
    )

    print(
        f"\nMaximum raw transport: "
        f"{np.nanmax(raw_transport):.3f} PW"
    )
    print(
        f"Minimum raw transport: "
        f"{np.nanmin(raw_transport):.3f} PW"
    )

    # --------------------------------------------------------
    # Sort latitude from south to north
    # --------------------------------------------------------

    lat_order = np.argsort(lat)
    lat = lat[lat_order]

    for name in transport_components:
        transport_components[name] = (
            transport_components[name][lat_order]
        )

    mass_transport = mass_transport[lat_order]

    # --------------------------------------------------------
    # Check that components sum to total
    # --------------------------------------------------------

    component_sum = (
        transport_components["Sensible"]
        + transport_components["Latent"]
        + transport_components["Geopotential"]
    )

    difference = np.nanmax(
        np.abs(component_sum - transport_components["Total"])
    )

    print(f"\nMaximum component-sum difference: {difference:.3e} PW")

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print(f"\n{experiment}:")
    print(f"  Timesteps: {len(days)}")
    print(f"  Latitude points: {len(lat)}")
    print(
        f"  Maximum total transport: "
        f"{np.nanmax(transport_components['Total']):.3f} PW"
    )
    print(
        f"  Minimum total transport: "
        f"{np.nanmin(transport_components['Total']):.3f} PW"
    )
    print(
        f"  Maximum absolute mass transport: "
        f"{np.nanmax(np.abs(mass_transport)):.3e} kg/s"
    )
    print(
        f"  Mass transport at equator: "
        f"{mass_transport[np.argmin(np.abs(lat))]:.3e} kg/s"
    )

    atm.close()
    ps_ds.close()

    return {
        "latitude": lat,
        "components": transport_components,
        "mass": mass_transport,
    }


# ============================================================
# 4. PROCESS BOTH EXPERIMENTS
# ============================================================

results = {}

for experiment, files in FILES.items():

    results[experiment] = calculate_transport(
        files["atm"],
        files["ps"],
        experiment
    )


# ============================================================
# 5. PLOT ENERGY TRANSPORT COMPONENTS
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
fig.subplots_adjust(left=0.09, right=0.87, bottom=0.13, top=0.86)

plot_components = {
    "Sensible": ":",
    "Latent": "--",
    "Geopotential": "-.",
    "Total": "-"
}

colors = {
    "Sensible": "C0",
    "Latent": "C1",
    "Geopotential": "C2",
    "Total": "black",
}

experiments = [
    ("piControl", "Pi-control atmospheric energy transport"),
    ("Snowball", "Snowball atmospheric energy transport")
]

labels = ["(a)", "(b)"]

for i, ax in enumerate(axes):

    experiment, title = experiments[i]
    lat = results[experiment]["latitude"]

    for component, linestyle in plot_components.items():

        ax.plot(
            lat,
            results[experiment]["components"][component],
            color=colors[component],
            linestyle=linestyle,
            linewidth=2.5 if component == "Total" else 1.8,
            label=component
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")

    ax.set_xlim(-90, 90)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Latitude [deg]", fontsize=12)

    ax.grid(True, alpha=0.3, linestyle="--")
    ax.tick_params(axis="both", labelsize=10)

    ax.legend(fontsize=10)

    # Panel label
    ax.text(
        0.0, 1.04,
        labels[i],
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False
    )

axes[0].set_ylabel("Energy transport [PW]", fontsize=12)

fig.tight_layout()

savename = PLOT_DIR / "atmospheric_energy_transport_components.png"

plt.savefig(
    savename,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSaved:", savename)

