
#!/usr/bin/env python3
"""
@author: Fredrik Bergelv
"""

import numpy as np
import xarray as xr

# Constants
rho_ice = 910.0       # kg m-3
latent_heat = 334000.0  # J kg-1
years = 25

# Read grid-cell areas
ds = xr.open_dataset("data/energy_loss/areacello_mpiom.nc")
area = ds["areacello"].squeeze().values

# Read cumulative removed thickness
data = np.loadtxt("data/energy_loss/removed_thickness_1850_1899.txt")

# MPIOM indices are 1-based: i = x, j = y
i = data[:, 0].astype(int) - 1
j = data[:, 1].astype(int) - 1
removed_thickness = data[:, 2]

# Get area for each affected grid cell
cell_area = area[j, i]

# Calculate removed volume, mass and latent-heat equivalent
volume = np.sum(removed_thickness * cell_area)
mass = volume * rho_ice
energy = mass * latent_heat

print(f"Total removed ice volume: {volume:.4e} m3")
print(f"Total removed ice mass:   {mass:.4e} kg")
print(f"Latent-heat equivalent:   {energy:.4e} J")
print(f"                         {energy/1e21:.4f} ZJ")
print(f"                         {energy/1e18:.4f} EJ")

# Convert to global-mean energy flux
earth_area = 4 * np.pi * (6.371e6)**2
seconds = years * 365.25 * 24 * 3600

flux = energy / (earth_area * seconds)

print(f"\nGlobal-mean energy flux:")
print(f"{flux:.6f} W m-2")


# Ocean-area mean equivalent flux
ocean_area = np.sum(area[area > 0])
ocean_flux = energy / (ocean_area * seconds)

print(f"\nOcean-area mean equivalent flux:")
print(f"{ocean_flux:.6f} W m-2")

ds.close()
