
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy.stats import linregress

# Constants
SIGMA = 5.670374419e-8
S0 = 1361.0

# Files
snow_file = "data/sbe_mpiom_temp-ice_echam-ice-snow_jsbach_snow_echam6_BOT_annual_global_mean.nc"
co2_file = "data/abrupt16xCO2_echam6_BOT_annual_global_mean.nc"
ctrl_file = "data/piControl-CR-course_echam6_BOT_20yr_global_mean.nc"

SKIP = 2

# --------------------------------------------------
# Load data
# --------------------------------------------------

ds_snow = xr.open_dataset(snow_file)
ds_ctrl = xr.open_dataset(ctrl_file)
ds_co2 = xr.open_dataset(co2_file)

# --------------------------------------------------
# Control reference values
# --------------------------------------------------

Ts_ctrl = float(ds_ctrl["tsurf"].mean().values)
OLR_ctrl = float((-ds_ctrl["trad0"]).mean().values)
SW_up_ctrl = float((-ds_ctrl["srad0u"]).mean().values)
SW_in_ctrl = float((ds_ctrl["srad0"] - ds_ctrl["srad0u"]).mean().values)

alpha_ctrl = float((ds_ctrl["albedo"]).mean().values)
epsilon_ctrl = OLR_ctrl / (SIGMA * Ts_ctrl**4)

print("\nCONTROL REFERENCE")
print("-----------------")
print(f"Surface temperature: {Ts_ctrl:.3f} K")
print(f"Surface albedo:    {alpha_ctrl:.4f}")
print(f"Effective emissivity:{epsilon_ctrl:.4f}")

# --------------------------------------------------
# Calculate feedback parameters
# --------------------------------------------------

def calculate_feedbacks(ds, label, skip=SKIP):
    Ts_all = ds["tsurf"].squeeze().values.astype(float)
    trad_all = ds["trad0"].squeeze().values.astype(float)
    srad_all = ds["srad0"].squeeze().values.astype(float)
    srad0u_all = ds["srad0u"].squeeze().values.astype(float)

    # Skip initial data points
    Ts = Ts_all[skip:]
    OLR = -trad_all[skip:]
    SW_up = -srad0u_all[skip:]
    SW_in = srad_all[skip:] - srad0u_all[skip:]

    # Temperature change relative to control
    dTs = Ts - Ts_ctrl

    # Planetary albedo and effective emissivity
    alpha = ds["albedo"].squeeze().values.astype(float)
    epsilon = OLR / (SIGMA * Ts**4)
    alpha=alpha[skip:]

    N = srad_all[skip:] + trad_all[skip:]
    fit_N = linregress(dTs, N)
    lambda_total = fit_N.slope
    err_total = fit_N.stderr


    if len(dTs) < 3:
        raise ValueError(f"{label}: fewer than three valid points after skipping {skip}.")

    # Linear regressions
    fit_alpha = linregress(dTs, alpha)
    fit_epsilon = linregress(dTs, epsilon)

    # Mean state over the fitted period
    mean_Ts = np.mean(Ts)
    mean_epsilon = np.mean(epsilon)

    # Feedback parameters
    lambda_alpha = -(S0 / 4.0) * fit_alpha.slope
    lambda_epsilon = -SIGMA * mean_Ts**4 * fit_epsilon.slope
    lambda_planck = -4.0 * mean_epsilon * SIGMA * mean_Ts**3
   

    # Regression standard errors propagated to feedback parameters
    err_alpha = (S0 / 4.0) * fit_alpha.stderr
    err_epsilon = SIGMA * mean_Ts**4 * fit_epsilon.stderr


    result = {"label": label, "lambda_alpha": lambda_alpha, "err_alpha": err_alpha, "lambda_epsilon": lambda_epsilon, "err_epsilon": err_epsilon, "lambda_planck": lambda_planck, "lambda_total": lambda_total, "err_total": err_total, "fit_alpha": fit_alpha, "fit_epsilon": fit_epsilon, "dTs": dTs, "alpha": alpha, "epsilon": epsilon, "mean_Ts": mean_Ts, "mean_epsilon": mean_epsilon, "fit_N": fit_N}

    return result

# --------------------------------------------------
# Calculate both experiments
# --------------------------------------------------

snow = calculate_feedbacks(ds_snow, "Snowball")
co2 = calculate_feedbacks(ds_co2, "Abrupt 16xCO2", skip=0)

# --------------------------------------------------
# Print numerical results
# --------------------------------------------------

def print_results(result):
    print(f"\n{result['label'].upper()}")
    print("-" * len(result["label"]))
    print(f"Albedo feedback:      {result['lambda_alpha']:.4f} +/- {result['err_alpha']:.4f} W m-2 K-1")
    print(f"Emissivity feedback:  {result['lambda_epsilon']:.4f} +/- {result['err_epsilon']:.4f} W m-2 K-1")
    print(f"Planck feedback:      {result['lambda_planck']:.4f} W m-2 K-1")
    print(f"Total feedback:       {result['lambda_total']:.4f} +/- {result['err_total']:.4f} W m-2 K-1")
    print(f"Mean surface temperature: {result['mean_Ts']:.3f} K")
    print(f"Mean effective emissivity: {result['mean_epsilon']:.4f}")
    print(f"Albedo regression R2:      {result['fit_alpha'].rvalue**2:.4f}")
    print(f"Emissivity regression R2:  {result['fit_epsilon'].rvalue**2:.4f}")

print_results(snow)
print_results(co2)

# --------------------------------------------------
# Plot both experiments and their linear fits
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
experiments = [(snow, "Snowball", "C0", "o"), (co2, "Abrupt 16xCO2", "C1", "s")]

# Common x-range for each panel
all_dTs = np.concatenate([snow["dTs"], co2["dTs"]])
x_min = np.min(all_dTs)
x_max = np.max(all_dTs)
xfit = np.linspace(-70, 10, 200)

# -------------------------
# Planetary albedo
# -------------------------

ax = axes[0]

for result, title, color, marker in experiments:
    fit = result["fit_alpha"]
    ax.scatter(result["dTs"], result["alpha"], color=color, marker=marker, label=f"{title} data")
    yfit = fit.intercept + fit.slope * xfit
    ax.plot(xfit, yfit, linestyle="--", color=color, label=f"{title} linear fit")

ax.axhline(y=1, color="black", linestyle="--", linewidth=0.8)
ax.axvline(x=0, color="black", linestyle="--", linewidth=0.8)
ax.set_xlabel(r"Surface temperature change [$^\circ$C]", fontsize=12)
ax.set_ylabel("Surface albedo")
ax.grid(True, alpha=0.3, linestyle="--")
ax.legend(fontsize=10)
ax.set_ylim(0,1.1)
ax.set_title("Surface albedo", fontsize=13)

# -------------------------
# Effective emissivity
# -------------------------

ax = axes[1]

for result, title, color, marker in experiments:
    fit = result["fit_epsilon"]
    ax.scatter(result["dTs"], result["epsilon"], color=color, marker=marker, label=f"{title} data")
    yfit = fit.intercept + fit.slope * xfit
    ax.plot(xfit, yfit, linestyle="--", color=color, label=f"{title} linear fit")

ax.axhline(y=1, color="black", linestyle="--", linewidth=0.8)
ax.axvline(x=0, color="black", linestyle="--", linewidth=0.8)
ax.set_xlabel(r"Surface temperature change [$^\circ$C]", fontsize=12)
ax.set_ylabel("Effective emissivity")
ax.grid(True, alpha=0.3, linestyle="--")
ax.legend(fontsize=10)
ax.set_ylim(0,1.1)
ax.set_title("Planetary emissivity", fontsize=13)

# -------------------------
# Final layout and save
# -------------------------

fig.suptitle("Radiative feedbacks to temperature change", fontsize=14)
fig.tight_layout()
fig.savefig("plots/radiative_feedback_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

# --------------------------------------------------
# LaTeX table
# --------------------------------------------------

print("\n\nLATEX TABLE")
print("-----------")
print(r"\begin{table}[H]")
print(r"\centering")
print(r"\caption{}")
print(r"\label{tab:feedbacks}")
print(r"\begin{tabular}{lcc}")
print(r"\hline")
print(r"Feedback [\si{\watt\per\meter\squared\per\kelvin}] & Snowball & Abrupt $16\times \text{CO}_2$ \\")
print(r"\hline")
print(f"Albedo & \SI{{{snow['lambda_alpha']:.3f}({snow['err_alpha']:.3f})}}{{}}   & \SI{{{co2['lambda_alpha']:.3f}({co2['err_alpha']:.3f})}}{{}} \\\\")
print(f"Emissivity & \SI{{{snow['lambda_epsilon']:.3f}({snow['err_epsilon']:.3f})}}{{}} & \SI{{{co2['lambda_epsilon']:.3f}({co2['err_epsilon']:.3f})}}{{}} \\\\")
print(f"Planck & \SI{{{snow['lambda_planck']:.3f}}}{{}} & \SI{{{co2['lambda_planck']:.3f}}}{{}} \\\\")
print(f"Total & \SI{{{snow['lambda_total']:.3f}({snow['err_total']:.3f})}}{{}} & \SI{{{co2['lambda_total']:.3f}({co2['err_total']:.3f})}}{{}} \\\\")
print(r"\hline")
print(r"\end{tabular}")
print(r"\vspace{2mm}")
print(r"\end{table}")

# --------------------------------------------------
# Close datasets
# --------------------------------------------------

ds_snow.close()
ds_ctrl.close()
ds_co2.close()

print("\nPlot saved to plots/radiative_feedback_comparison.png")

