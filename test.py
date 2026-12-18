#!/usr/bin/env python3
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

map_file = "data/sbe_mpiom_temp-ice_echam-ice-snow_jsbach_snow_echam6_BOT_annual_spatial_mean.nc"
n_avg = 5

ds = xr.open_dataset(map_file)
print("Variables:", list(ds.data_vars))

def tm(var):
    da = ds[var]
    if "time" in da.dims:
        da = da.isel(time=slice(-n_avg, None)).mean("time")
    return np.squeeze(da.values)

lat = ds["lat"].values
lon = ds["lon"].values

srads, sradsu = tm("srads"), tm("sradsu")
with np.errstate(divide="ignore", invalid="ignore"):
    alb_flux = -sradsu / (srads - sradsu)

fields = {"Albedo from fluxes": (alb_flux, 0, 1)}
if "albedo" in ds:
    fields["Albedo (model var)"] = (tm("albedo"), 0, 1)
    fields["Flux albedo - model albedo"] = (alb_flux - tm("albedo"), -0.2, 0.2)
fields["srads (net surface SW down)"] = (srads, None, None)
fields["sradsu (SW up)"] = (sradsu, None, None)

# Likely names in ECHAM6/JSBACH output: check the printed variable list
for name, label in [("aclcov", "Cloud cover"), ("sn", "Snow depth (w.eq.)"),
                    ("slm", "Land mask"), ("glac", "Glacier mask"),
                    ("tsurf", "Surface temp [K]"), ("friac", "Ice fraction")]:
    if name in ds:
        fields[label] = (tm(name), None, None)

n = len(fields)
ncol = 3
nrow = int(np.ceil(n / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.6 * nrow))
axes = np.atleast_1d(axes).ravel()

for ax, (title, (f, vmin, vmax)) in zip(axes, fields.items()):
    im = ax.pcolormesh(lon, lat, f, shading="auto", vmin=vmin, vmax=vmax,
                       cmap="RdBu_r" if "-" in title else "viridis")
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax)
for ax in axes[n:]:
    ax.axis("off")
fig.tight_layout()
fig.savefig("plots/albedo_diagnostics.png", dpi=200)

# Numbers for the dark regions vs the rest of the tropics
boxes = {"Amazon": (-15, 0, 285, 310), "Congo": (-5, 5, 12, 30), "Tropics": (-20, 20, 0, 360)}
print("\nRegion means")
for bname, (la0, la1, lo0, lo1) in boxes.items():
    m = ((lat[:, None] >= la0) & (lat[:, None] <= la1) &
         (lon[None, :] >= lo0) & (lon[None, :] <= lo1))
    line = f"{bname:8s}"
    for title, (f, _, _) in fields.items():
        if "-" in title:
            continue
        line += f" | {title[:14]}: {np.nanmean(f[m]):.3f}"
    print(line)

# Is the darkness a real model result or a formula artefact?
ok = np.isfinite(alb_flux)
print("\nFraction of cells with flux albedo < 0 or > 1:",
      f"{np.mean((alb_flux[ok] < 0) | (alb_flux[ok] > 1)):.3%}")


for v in ["sn", "snc", "alsol", "albedo", "tsurf"]:
    f = tm(v)
    box = (lat[:, None] >= -5) & (lat[:, None] <= 5) & (lon[None, :] >= 290) & (lon[None, :] <= 300)
    print(v, "min/mean/max:", np.nanmin(f[box]), np.nanmean(f[box]), np.nanmax(f[box]))

box = (lat[:, None] >= -5) & (lat[:, None] <= 5) & (lon[None, :] >= 290) & (lon[None, :] <= 300)
plt.scatter(tm("sn")[box], tm("alsol")[box])
plt.xlabel("sn [m w.eq.]"); plt.ylabel("land albedo"); plt.show()
