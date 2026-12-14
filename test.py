
#!/usr/bin/env python3
"""
Planetary albedo feedback analysis
@author: Fredrik Bergelv
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy.stats import linregress

# --------------------------------------------------
# Files and settings
# --------------------------------------------------

snow_file = "data/sbe_mpiom_temp-ice_echam-ice-snow_jsbach_snow_echam6_BOT_annual_global_mean.nc"
co2_file = "data/abrupt16xCO2_echam6_BOT_annual_global_mean.nc"
ctrl_file = "data/piControl-CR-course_echam6_BOT_20yr_global_mean.nc"


SKIP_SNOW = 2
SKIP_CO2 = 0

S0 = 1361.0

# --------------------------------------------------
# Load data
# --------------------------------------------------

ds_snow = xr.open_dataset(snow_file)
ds_co2 = xr.open_dataset(co2_file)
ds_ctrl = xr.open_dataset(ctrl_file)

# --------------------------------------------------
# Calculate global means
# --------------------------------------------------

def global_mean(ds, variable):
    data = ds[variable]

    if "lat" in data.dims:
        weights = np.cos(np.deg2rad(ds["lat"]))
        data = data.weighted(weights).mean(dim="lat")

    other_dims = [dim for dim in data.dims if dim != "time"]
    if other_dims:
        data = data.mean(dim=other_dims)

    return np.atleast_1d(np.asarray(data.values).squeeze())

# --------------------------------------------------
# Calculate surface and planetary albedo
# --------------------------------------------------

def calculate_albedos(ds):
    surface_albedo = global_mean(ds, "albedo")
    SW = global_mean(ds, "srad0")
    SW_up = global_mean(ds, "srad0u")

    planetary_albedo = -SW_up / (SW - SW_up)

    return surface_albedo, planetary_albedo

# --------------------------------------------------
# Control reference values
# --------------------------------------------------

T_ctrl = np.nanmean(global_mean(ds_ctrl, "tsurf"))
surface_ctrl, planetary_ctrl = calculate_albedos(ds_ctrl)

surface_ctrl = np.nanmean(surface_ctrl)
planetary_ctrl = np.nanmean(planetary_ctrl)

# --------------------------------------------------
# Print mean albedo comparison
# --------------------------------------------------

datasets = {
    "Control": ds_ctrl,
    "Snowball": ds_snow,
    "Abrupt 16xCO2": ds_co2
}

print("\nSURFACE VS PLANETARY ALBEDO")
print("-" * 75)
print(f"{'Experiment':<20} {'Surface':>12} {'Planetary':>12} {'Difference':>12}")
print("-" * 75)

for name, dataset in datasets.items():
    surface, planetary = calculate_albedos(dataset)

    surface_mean = np.nanmean(surface)
    planetary_mean = np.nanmean(planetary)
    difference = planetary_mean - surface_mean

    print(f"{name:<20} {surface_mean:>12.4f} {planetary_mean:>12.4f} {difference:>12.4f}")

print("-" * 75)

# --------------------------------------------------
# Calculate albedo feedbacks
# --------------------------------------------------

def calculate_feedbacks(ds, name, skip):
    T = global_mean(ds, "tsurf")
    surface_albedo, planetary_albedo = calculate_albedos(ds)

    dT = T - T_ctrl
    d_surface = surface_albedo - surface_ctrl
    d_planetary = planetary_albedo - planetary_ctrl

    valid = np.isfinite(dT) & np.isfinite(d_surface) & np.isfinite(d_planetary)

    dT = dT[valid]
    d_surface = d_surface[valid]
    d_planetary = d_planetary[valid]

    if len(dT) <= skip + 1:
        raise ValueError(f"Not enough valid data points for {name} after skipping {skip} points.")

    fit_dT = dT[skip:]
    fit_surface = d_surface[skip:]
    fit_planetary = d_planetary[skip:]

    surface_fit = linregress(fit_dT, fit_surface)
    planetary_fit = linregress(fit_dT, fit_planetary)

    lambda_surface = -(S0 / 4.0) * surface_fit.slope
    lambda_planetary = -(S0 / 4.0) * planetary_fit.slope

    return {
        "name": name,
        "dT": dT,
        "d_surface": d_surface,
        "d_planetary": d_planetary,
        "fit_dT": fit_dT,
        "surface_slope": surface_fit.slope,
        "surface_intercept": surface_fit.intercept,
        "surface_r2": surface_fit.rvalue**2,
        "surface_lambda": lambda_surface,
        "surface_error": (S0 / 4.0) * surface_fit.stderr,
        "planetary_slope": planetary_fit.slope,
        "planetary_intercept": planetary_fit.intercept,
        "planetary_r2": planetary_fit.rvalue**2,
        "planetary_lambda": lambda_planetary,
        "planetary_error": (S0 / 4.0) * planetary_fit.stderr
    }

# --------------------------------------------------
# Run feedback calculations
# --------------------------------------------------

snow = calculate_feedbacks(ds_snow, "Snowball", SKIP_SNOW)
co2 = calculate_feedbacks(ds_co2, "Abrupt 16xCO2", SKIP_CO2)

results = [snow, co2]

# --------------------------------------------------
# Print feedback results
# --------------------------------------------------

print("\nALBEDO FEEDBACK PARAMETERS")
print("-" * 95)
print(f"{'Experiment':<20} {'Surface feedback':>22} {'Planetary feedback':>24}")
print(f"{'':<20} {'W m-2 K-1':>22} {'W m-2 K-1':>24}")
print("-" * 95)

for result in results:
    print(f"{result['name']:<20} {result['surface_lambda']:>15.4f} ± {result['surface_error']:<5.4f} {result['planetary_lambda']:>15.4f} ± {result['planetary_error']:<5.4f}")

print("-" * 95)

# --------------------------------------------------
# Print LaTeX table
# --------------------------------------------------

print("\nLATEX TABLE")
print(r"\begin{table}[ht]")
print(r"\centering")
print(r"\caption{Surface and planetary albedo feedback parameters.}")
print(r"\begin{tabular}{lcc}")
print(r"\hline")
print(r"Experiment & Surface albedo feedback & Planetary albedo feedback \\")
print(r"\hline")

for result in results:
    print(f"{result['name']} & ${result['surface_lambda']:.3f} \\pm {result['surface_error']:.3f}$ & ${result['planetary_lambda']:.3f} \\pm {result['planetary_error']:.3f}$ \\\\")

print(r"\hline")
print(r"\end{tabular}")
print(r"\end{table}")

# --------------------------------------------------
# Plot albedo changes and linear fits
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

colors = {
    "surface": "C0",
    "planetary": "C1"
}

for ax, result in zip(axes, results):

    ax.scatter(result["dT"], result["d_surface"], color=colors["surface"], label="Surface albedo", zorder=3)
    ax.scatter(result["dT"], result["d_planetary"], color=colors["planetary"], label="Planetary albedo", zorder=3)

    xfit = np.linspace(np.min(result["fit_dT"]), np.max(result["fit_dT"]), 100)

    surface_yfit = result["surface_slope"] * xfit + result["surface_intercept"]
    planetary_yfit = result["planetary_slope"] * xfit + result["planetary_intercept"]

    ax.plot(xfit, surface_yfit, color=colors["surface"], linestyle="--", label=f"Surface fit: {result['surface_lambda']:.3f} W m$^{{-2}}$ K$^{{-1}}$")
    ax.plot(xfit, planetary_yfit, color=colors["planetary"], linestyle="--", label=f"Planetary fit: {result['planetary_lambda']:.3f} W m$^{{-2}}$ K$^{{-1}}$")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_title(result["name"])
    ax.set_xlabel("Change in global surface temperature (K)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

axes[0].set_ylabel("Change in albedo")
fig.suptitle("Surface and planetary albedo feedback")
fig.tight_layout()

plt.savefig("plots/surface_planetary_albedo_feedback.png", dpi=300, bbox_inches="tight")
plt.show()

# --------------------------------------------------
# Close datasets
# --------------------------------------------------

ds_snow.close()
ds_co2.close()
ds_ctrl.close()

