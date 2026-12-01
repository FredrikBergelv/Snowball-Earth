
#!/usr/bin/env python3
"""
Approximate atmospheric meridional energy transport
for the control and Snowball simulations.
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

# Constants
a = 6.371e6          # Earth radius [m]
g = 9.80665          # Gravity [m/s2]
cp = 1004.0          # Specific heat of dry air [J/(kg K)]
Lv = 2.5e6           # Latent heat of vaporisation [J/kg]

# Reference enthalpy to reduce spurious transport
# caused by small residual mass fluxes.
h_ref = cp * 273.15

# Input files
files = {
    "Control": "data/ATM_1850-1869_mean_ctrl.nc",
    "Snowball": "data/ATM_1890-1899_mean.nc"
}


def calc_energy_transport(filename):

    ds = xr.open_dataset(filename).sortby("plev")

    # Extract time-mean atmospheric fields
    T = ds["var130"].isel(time=0)
    u = ds["var131"].isel(time=0)
    v = ds["var132"].isel(time=0)
    q = ds["var133"].isel(time=0)
    phi = ds["var156"].isel(time=0)

    # Put dimensions in the order latitude, longitude, pressure
    T = T.transpose("lat", "lon", "plev").values
    u = u.transpose("lat", "lon", "plev").values
    v = v.transpose("lat", "lon", "plev").values
    q = q.transpose("lat", "lon", "plev").values
    phi = phi.transpose("lat", "lon", "plev").values

    lat = ds.lat.values
    plev = ds.plev.values

    # Atmospheric energy per unit mass [J/kg]
    h = cp * T + phi + Lv * q + 0.5 * (u**2 + v**2)

    # Meridional energy flux per unit mass
    flux = v * (h - h_ref)

    # Integrate vertically using the trapezoidal rule.
    # Only integrate layers where both pressure levels are valid.
    dp = np.diff(plev)

    valid = (
        np.isfinite(flux[..., :-1]) &
        np.isfinite(flux[..., 1:])
    )

    layer_integral = (
        0.5 * (flux[..., :-1] + flux[..., 1:]) *
        dp[None, None, :]
    )

    layer_integral = np.where(valid, layer_integral, 0.0)

    # Vertically integrated transport per unit area [W/m]
    column_integral = np.sum(layer_integral, axis=2) / g

    # Zonal mean [W/m]
    zonal_mean = np.mean(column_integral, axis=1)

    # Multiply by latitude-circle circumference [m]
    # and convert to petawatts (PW).
    transport = (
        2 * np.pi * a *
        np.cos(np.deg2rad(lat)) *
        zonal_mean / 1e15
    )

    ds.close()

    return lat, transport


# Calculate both simulations
results = {}

for name, filename in files.items():
    lat, transport = calc_energy_transport(filename)
    results[name] = transport


# Plot
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(lat, results["Control"], color="C1", label="Control, atmosphere")

ax.plot(lat, results["Snowball"], color="C0", label="Snowball, atmosphere")

ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

ax.set_xlim(-90, 90)
ax.set_xlabel("Latitude [deg]", fontsize=12)
ax.set_ylabel("Energy transport [PW]", fontsize=12)

ax.set_title("Meridional atmospheric energy transport", fontsize=14)

ax.legend()
ax.grid(True, alpha=0.3, linestyle="--")

ax.tick_params(labelsize=10)

plt.tight_layout()

savename = "plots/" + "meridonal_energy_transport.png"

plt.savefig(savename, dpi=300, bbox_inches="tight")

#plt.show()
print("\nSaved:", savename)

