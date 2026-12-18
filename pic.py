
#!/usr/bin/env python3
"""
@author: Fredrik Bergelv

Photo-like render of the Snowball Earth from space using model data.
"""

import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter


# ============================================================
# SETTINGS
# ============================================================

data_dir = "data/"
output_dir = "plots/"
os.makedirs(output_dir, exist_ok=True)

# 2D (lat, lon) file, CHANGE THIS to your map file
map_file = data_dir + "sbe_mpiom_temp-ice_echam-ice-snow_jsbach_snow_echam6_BOT_annual_spatial_mean.nc"
#map_file = "../Climate_sensitivity_lab/data/abrupt2xCO2_echam6_BOT_annual_spatial_mean.nc"

n_avg = 5                      # number of last time steps to average
albedo_from_fluxes = True      # True: -srads_up/(srads_down) from srads and sradsu, False: use albedo_var
albedo_var = "albedo"
cloud_var = "aclcov"           # total cloud cover (0-1), set to None for no clouds

image_size = 4000              # pixels (square image)
globe_radius = 0.4#0.62            # globe radius as a fraction of half the image width
view_lat = 20.0                # latitude of the point facing the camera
view_lon = 0.0                 # longitude of the point facing the camera
sun_lat = 10.0
sun_lon = view_lon - 45.0      # sun position, negative = lit from the left

cloud_strength = 0.85
atmos_strength = 1.3
glow_strength = 1.0
ambient = 0.025                # night side brightness
n_stars = 4000
seed = 3

savename = "snowball_globe.png"
show_YN = False

# Albedo to colour (deep ocean -> land -> thin ice -> snow)
alb_nodes = np.array([0.0, 0.08, 0.2, 0.35, 0.55, 0.75, 1.0])
alb_colors = np.array([
    [0.02, 0.05, 0.15],
    [0.03, 0.10, 0.28],
    [0.20, 0.30, 0.35],
    [0.40, 0.36, 0.30],
    [0.70, 0.78, 0.86],
    [0.90, 0.95, 1.00],
    [1.00, 1.00, 1.00],
])
atmos_color = np.array([0.35, 0.55, 1.0])


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def time_mean(ds, var):
    da = ds[var]
    if "time" in da.dims:
        da = da.isel(time=slice(-n_avg, None)).mean("time")
    return np.squeeze(da.values)


def make_sampler(lat, lon, field):
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float) % 360.0
    field = np.nan_to_num(np.asarray(field, dtype=float))

    if lat[0] > lat[-1]:
        lat = lat[::-1]
        field = field[::-1, :]

    order = np.argsort(lon)
    lon = lon[order]
    field = field[:, order]

    # Wrap in longitude so the interpolation is seamless over 0/360
    lon_ext = np.concatenate([[lon[-1] - 360.0], lon, [lon[0] + 360.0]])
    field_ext = np.concatenate([field[:, -1:], field, field[:, :1]], axis=1)

    return RegularGridInterpolator((lat, lon_ext), field_ext, bounds_error=False, fill_value=None)


def sample(interp, lat_deg, lon_deg, near):
    out = np.zeros(lat_deg.shape)
    out[near] = interp(np.column_stack([lat_deg[near], lon_deg[near]]))
    return out


def unit(v):
    return v / np.linalg.norm(v)


def geo_vector(lat_deg, lon_deg):
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


# ============================================================
# LOAD DATA
# ============================================================

ds = xr.open_dataset(map_file)

lat_data = ds["lat"].values
lon_data = ds["lon"].values

if albedo_from_fluxes:
    srads = time_mean(ds, "srads")
    sradsu = time_mean(ds, "sradsu")
    with np.errstate(divide="ignore", invalid="ignore"):
        alb_field = -sradsu / (srads - sradsu)
    alb_field = np.clip(np.nan_to_num(alb_field, nan=0.0), 0.0, 1.0)
else:
    alb_field = np.clip(time_mean(ds, albedo_var), 0.0, 1.0)

alb_interp = make_sampler(lat_data, lon_data, alb_field)

cloud_interp = None
if cloud_var is not None and cloud_var in ds:
    cloud_field = time_mean(ds, cloud_var)
    if np.nanmax(cloud_field) > 1.5:
        cloud_field = cloud_field / 100.0
    cloud_interp = make_sampler(lat_data, lon_data, np.clip(cloud_field, 0.0, 1.0))

ds.close()


# ============================================================
# GEOMETRY: ORTHOGRAPHIC PROJECTION (pixel -> lat/lon)
# ============================================================

N = image_size
xs = np.linspace(-1, 1, N)
X, Y = np.meshgrid(xs, -xs)

x = X / globe_radius
y = Y / globe_radius
rho = np.hypot(x, y)

px = (2.0 / N) / globe_radius
near = rho <= 1.0 + 2 * px

rho_c = np.clip(rho, 1e-9, 1.0)
c = np.arcsin(rho_c)

phi0 = np.radians(view_lat)
lam0 = np.radians(view_lon)

lat = np.arcsin(np.cos(c) * np.sin(phi0) + y * np.sin(c) * np.cos(phi0) / rho_c)
lon = lam0 + np.arctan2(x * np.sin(c), rho_c * np.cos(phi0) * np.cos(c) - y * np.sin(phi0) * np.sin(c))

lat_deg = np.degrees(lat)
lon_deg = np.degrees(lon) % 360.0


# ============================================================
# SURFACE COLOUR
# ============================================================

alb = sample(alb_interp, lat_deg, lon_deg, near)

rgb = np.stack([np.interp(alb, alb_nodes, alb_colors[:, k]) for k in range(3)], axis=-1)

# Clouds
if cloud_interp is not None:
    cloud = sample(cloud_interp, lat_deg, lon_deg, near)
    cloud_alpha = np.clip(cloud, 0, 1) ** 1.3 * cloud_strength
    rgb = rgb * (1 - cloud_alpha[..., None]) + cloud_alpha[..., None] * 1.0


# ============================================================
# LIGHTING
# ============================================================

sun_vec = unit(geo_vector(sun_lat, sun_lon))
view_vec = unit(geo_vector(view_lat, view_lon))

normal = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)

dot = normal @ sun_vec
lit = np.clip(dot, 0, 1)
shade = ambient + (1 - ambient) * lit ** 0.8

shaded = rgb * shade[..., None]

# Ocean glint (only where the albedo is ocean-like)
half_vec = unit(sun_vec + view_vec)
spec = np.clip(normal @ half_vec, 0, 1) ** 120 * (alb < 0.12) * (lit > 0)
shaded = shaded + spec[..., None] * 0.7

# Atmospheric haze near the limb, mostly on the lit side
z = np.cos(c)
haze = (1 - z) ** 3 * np.clip(dot + 0.25, 0, 1)
shaded = shaded * (1 - 0.35 * haze[..., None]) + haze[..., None] * atmos_color * atmos_strength


# ============================================================
# SPACE: STARS AND ATMOSPHERE GLOW
# ============================================================

rng = np.random.default_rng(seed)

stars = np.zeros((N, N))
iy = rng.integers(0, N, n_stars)
ix = rng.integers(0, N, n_stars)
stars[iy, ix] = rng.random(n_stars) ** 5

bright = rng.random(n_stars) < 0.03
stars_big = np.zeros((N, N))
stars_big[iy[bright], ix[bright]] = 1.0

stars = gaussian_filter(stars, 0.7) * 6 + gaussian_filter(stars_big, 1.6) * 40
stars = np.clip(stars, 0, 1)

star_tint = np.array([1.0, 0.97, 0.92])
background = stars[..., None] * star_tint

# Sun direction in camera coordinates (right = east, up = north) for the rim glow
right = unit(np.cross(np.array([0.0, 0.0, 1.0]), view_vec))
up = np.cross(view_vec, right)
sx, sy = sun_vec @ right, sun_vec @ up

limb_lit = np.clip((x * sx + y * sy) / np.clip(rho, 1e-9, None) + 0.4, 0, 1)
outside = rho > 1.0
glow = np.exp(-(rho - 1.0) / 0.035) * outside * limb_lit
glow2 = np.exp(-(rho - 1.0) / 0.15) * outside * limb_lit * 0.25

background = background * (1 - np.clip(glow * 2, 0, 1))[..., None]
background = background + (glow + glow2)[..., None] * atmos_color * glow_strength


# ============================================================
# COMBINE AND SAVE
# ============================================================

edge = np.clip((1.0 - rho) / px + 0.5, 0, 1)

shaded = np.nan_to_num(shaded, nan=0.0, posinf=0.0, neginf=0.0)
background = np.nan_to_num(background, nan=0.0, posinf=0.0, neginf=0.0)

img = edge[..., None] * shaded + (1 - edge[..., None]) * background
img = np.clip(np.nan_to_num(img, nan=0.0), 0, 1)

plt.imsave(output_dir + savename, img)

print("Saved:", output_dir + savename)

if show_YN:
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img)
    ax.axis("off")
    plt.show()
