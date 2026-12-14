import xarray as xr
import matplotlib.pyplot as plt

files = {
    "Snowball": "data/MPIOM/sbe_mpiom_temp-ice_echam-ice-snow_jsbach_snow_mpiom_ocean.nc",
    "piControl": "data/MPIOM/piControl-CR-course_mpiom_ocean.nc",
}

fig, ax = plt.subplots(figsize=(7, 5))

for name, path in files.items():
    ds = xr.open_dataset(path)

    amoc = ds["amoc26n"].squeeze()

    time = ds["time"].values

    ax.plot(time, amoc, label=name)

ax.set_xlabel("Time")
ax.set_ylabel("AMOC strength (Sv)")
ax.set_title("Atlantic Meridional Overturning Circulation at 26°N")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("plots/amoc_comparison.png", dpi=300)
plt.show()
