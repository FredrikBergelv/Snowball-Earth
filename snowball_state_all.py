
#!/usr/bin/env python3
"""
@author: Fredrik Bergelv
"""

import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.ticker import MaxNLocator
import cmocean as cmo
from matplotlib.colors import LinearSegmentedColormap


# --------------------------------------------------
# Settings
# --------------------------------------------------

#plotdata = "sbe_ocean_05_temp"
#plotdata = "sbe_ocean_15_temp"
#plotdata = "sbe_ocean_temp_and_ice"
plotdata = "sbe_mpiom_temp-ice_echam-ice-snow_jsbach_snow"

data_dir = "data/"
output_dir = "plots/"

show_YN = False

temperature_levels = np.linspace(-105, 0, 22)

snow_levels = np.linspace(0, 8.4, 21+1)

ice_levels = np.linspace(0, 1, 20+1)

cloud_levels = np.linspace(-1, 1, 21)

colors = ["purple", "indigo", "darkblue", "royalblue", "cornflowerblue", "lightblue", "white"]
cool_cmap = LinearSegmentedColormap.from_list("negative_temps", colors, N=256)

fixed_bbox = None


# --------------------------------------------------
# Open data
# --------------------------------------------------

spatial_data_path = (data_dir + plotdata +"_echam6_BOT_annual_spatial_mean.nc")
global_data_path = (data_dir + plotdata + "_echam6_BOT_annual_global_mean.nc")

ds_spatial = xr.open_dataset(spatial_data_path)
ds_global = xr.open_dataset(global_data_path)

ds_ctrl = xr.open_dataset(r'data/piControl-CR-course_echam6_BOT_20yr_global_mean.nc')
ds_ctrl_spatial = xr.open_dataset(r'data/piControl-CR-course_echam6_BOT_annual_spatial_mean.nc')

# --------------------------------------------------
# Extract variables
# --------------------------------------------------


# The year spatial fields
ntime = -1

temperature_map = ds_spatial["tsurf"].isel(time=ntime) - 273.15

ice_map = ds_spatial["seaice"].isel(time=ntime)

snow_map = ds_spatial["sn"].isel(time=ntime)

# Time series
global_temperature = (ds_global["tsurf"].squeeze() - 273.15)
time = ds_global["time"].values / 1e4
time = np.round(time,0) + (np.round(time,2)-np.round(time,0)) / 0.12 

# Cloud fraction
cloud_map = ds_spatial["aclcov"].isel(time=ntime)
cloud_map_ctrl = ds_ctrl_spatial["aclcov"].isel(time=ntime)

dcloud = cloud_map - cloud_map_ctrl

# Wind speed fraction
u10_map = ds_spatial["u10"].isel(time=ntime)
v10_map = ds_spatial["v10"].isel(time=ntime)

wind_speed = np.sqrt(u10_map**2 + v10_map**2)

# Albedo
albedo_map = ds_spatial["albedo"].isel(time=ntime)
albedo_ctrl = ds_ctrl_spatial["albedo"].mean(dim="time")
dalbedo = albedo_map - albedo_ctrl

# Cloud liquid path
cloud_liquid = ds_spatial["xlvi"].isel(time=ntime)
cloud_ice = ds_spatial["xivi"].isel(time=ntime)
total_cloud_water = cloud_liquid + cloud_ice

cloud_liquid_ctrl = ds_ctrl_spatial["xlvi"].mean(dim="time")
cloud_ice_ctrl = ds_ctrl_spatial["xivi"].mean(dim="time")
total_cloud_water_ctrl = cloud_liquid_ctrl + cloud_ice_ctrl

cloud_water_change = (total_cloud_water - total_cloud_water_ctrl)/total_cloud_water_ctrl

# Gregory things
Tctrl = float(ds_ctrl["tsurf"].squeeze() - 273.15)
Nctrl = float((ds_ctrl["trad0"] + ds_ctrl["srad0"]).squeeze())

Ndata = (ds_global["trad0"] + ds_global["srad0"]).values.squeeze()

dT = np.asarray(global_temperature.values - Tctrl).squeeze()
dN = np.asarray(Ndata - Nctrl).squeeze()


# Last year 
last_year = ds_spatial["time"].values[ntime]
simulation_years = int((ds_spatial["time"].values[-1]- ds_spatial["time"].values[0]) / 1e4) + 1


print("Simulation:", plotdata)
print("Simulation duration:", simulation_years, "years")
print("Final time step:", last_year)

print("Final surface temperature range:",float(temperature_map.min()),"to",float(temperature_map.max()),"°C")


# --------------------------------------------------
# 1. Final-year surface temperature map
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5),subplot_kw={"projection": ccrs.Robinson()})

# Calculate tight bounding box only for the first map
if fixed_bbox is None:
    fixed_bbox = fig.get_tightbbox(
        fig.canvas.get_renderer()
    )

im = temperature_map.plot(
    ax=ax,
    transform=ccrs.PlateCarree(),
    cmap=cool_cmap,
    levels=temperature_levels,
    add_colorbar=False
    )

ax.set_global()
ax.coastlines(linewidth=0.7)
ax.add_feature(cfeature.BORDERS, linewidth=0.3)

ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")

cbar = fig.colorbar(im, ax=ax, orientation="vertical", pad=0.06, shrink=0.75)

cbar.set_label(r"Temperature [$^\circ$C]", fontsize=12)

ax.set_title(f"Mean surface temperature after {simulation_years} years", fontsize=14)
#ax.text(0.5, -0.1, "MPIOM pot. temp. & sea ice, ECHAM sea ice, JSBACH snow", transform=ax.transAxes, ha="center", fontsize=10)

savename = "snowball_all_temperature.png"
plt.savefig(output_dir + savename, dpi=300, bbox_inches=fixed_bbox)#, bbox_inches="tight")

print("Saved", savename)

if show_YN:
    plt.show()
else:
    plt.close(fig)


# --------------------------------------------------
# 2. Final-year sea-ice map
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5), subplot_kw={"projection": ccrs.Robinson()})

im = ice_map.plot(
    ax=ax,
    transform=ccrs.PlateCarree(),
    cmap=cmo.cm.ice,
    levels=ice_levels,
    vmin=0,
    vmax=1,
    zorder=1,   
    add_colorbar=False
    )

ax.set_global()
ax.coastlines(linewidth=0.7, zorder=3)
ax.add_feature(cfeature.BORDERS, linewidth=0.3, zorder=3)
ax.add_feature(cfeature.LAND, facecolor="lightgrey", edgecolor="none", zorder=2)

ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")

cbar = fig.colorbar(im, ax=ax, orientation="vertical", pad=0.06, shrink=0.75)

cbar.set_label("Sea ice fraction", fontsize=12)

ax.set_title(f"Mean sea ice cover after {simulation_years} years", fontsize=14)
#ax.text(0.5, -0.1, "MPIOM pot. temp. & sea ice, ECHAM sea ice, JSBACH snow", transform=ax.transAxes, ha="center", fontsize=10)

savename = "snowball_all_sea_ice.png"
plt.savefig(output_dir + savename, dpi=300, bbox_inches=fixed_bbox)#, bbox_inches="tight")

print("Saved", savename)

if show_YN:
    plt.show()
else:
    plt.close(fig)

# --------------------------------------------------
# 3. Final-year snow map
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5), subplot_kw={"projection": ccrs.Robinson()})

im = snow_map.plot(
    ax=ax,
    transform=ccrs.PlateCarree(),
    cmap=cmo.cm.rain,
    levels=snow_levels,
    vmin=0,
    add_colorbar=False
    )

ax.set_global()
ax.coastlines(linewidth=0.7)
ax.add_feature(cfeature.BORDERS, linewidth=0.3)

ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")

cbar = fig.colorbar(im, ax=ax, orientation="vertical", pad=0.06, shrink=0.75)

cbar.set_label("Water equivalent depth [m]", fontsize=12)

ax.set_title(f"Mean snow depth after {simulation_years} years", fontsize=14)
#ax.text(0.5, -0.1, "MPIOM pot. temp. & sea ice, ECHAM sea ice, JSBACH snow", transform=ax.transAxes, ha="center", fontsize=10)

savename = "snowball_all_snow.png"
plt.savefig(output_dir + savename, dpi=300, bbox_inches=fixed_bbox)#, bbox_inches="tight")

print("Saved", savename)

if show_YN:
    plt.show()
else:
    plt.close(fig)


# --------------------------------------------------
# 4. Final-year cloud-cover map
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5),subplot_kw={"projection": ccrs.Robinson()})

im = dcloud.plot(
    ax=ax,
    transform=ccrs.PlateCarree(),
    cmap=cmo.cm.diff,
    levels=cloud_levels,
    vmin=0,
    vmax=1,
    add_colorbar=False
    )

ax.set_global()
ax.coastlines(linewidth=0.7)
ax.add_feature(cfeature.BORDERS, linewidth=0.3)

ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")

cbar = fig.colorbar(im, ax=ax, orientation="vertical", pad=0.06, shrink=0.75)

cbar.set_label("Cloud cover change", fontsize=12)

ax.set_title(f"Mean change in total cloud cover after {simulation_years} years", fontsize=14)

#ax.text(0.5, -0.1, "MPIOM pot. temp. & sea ice, ECHAM sea ice, JSBACH snow", transform=ax.transAxes, ha="center", fontsize=10)

savename = "snowball_all_cloud.png"

plt.savefig(output_dir + savename, dpi=300, bbox_inches=fixed_bbox)#, bbox_inches="tight")

print("Saved", savename)

if show_YN:
    plt.show()
else:
    plt.close(fig)



# --------------------------------------------------
# 5. Final-year wind map with vectors
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(8, 5),
    subplot_kw={"projection": ccrs.Robinson()}
)

# Background: wind speed
im = wind_speed.plot(
    ax=ax,
    transform=ccrs.PlateCarree(),
    cmap=cmo.cm.tempo,
    levels=20,
    add_colorbar=False
)

# Wind vectors
lon, lat = np.meshgrid(ds_spatial["lon"].values, ds_spatial["lat"].values)

skip = 2

q = ax.quiver(
    lon[::skip, ::skip],
    lat[::skip, ::skip],
    u10_map.values[::skip, ::skip],
    v10_map.values[::skip, ::skip],
    transform=ccrs.PlateCarree(),
    color="black",
    scale=140,
    width=0.002
    )

ax.set_global()
ax.coastlines(linewidth=0.7)
ax.add_feature(cfeature.BORDERS, linewidth=0.3)

ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")

cbar = fig.colorbar(im, ax=ax, orientation="vertical", pad=0.06, shrink=0.75)
cbar.set_label("wind speed [m s$^{-1}$]", fontsize=12)

ax.set_title(f"Mean 10 m wind after {simulation_years} years", fontsize=14)

savename = "snowball_all_wind.png"
plt.savefig(output_dir + savename, dpi=300, bbox_inches=fixed_bbox)#, bbox_inches="tight")

print("Saved", savename)

if show_YN:
    plt.show()
else:
    plt.close(fig)


# --------------------------------------------------
# Change in total cloud water path
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5),subplot_kw={"projection": ccrs.Robinson()})

im = cloud_water_change.plot(
    ax=ax,
    transform=ccrs.PlateCarree(),
    cmap="BrBG",
    levels=cloud_levels,
    add_colorbar=False
    )

ax.set_global()
ax.coastlines(linewidth=0.7)
ax.add_feature(cfeature.BORDERS, linewidth=0.3)

ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")

cbar = fig.colorbar(im, ax=ax, orientation="vertical", pad=0.06, shrink=0.75)

cbar.set_label("Relative change in water path", fontsize=12)

ax.set_title(f"Change in mean cloud water path after {simulation_years} years", fontsize=14)

savename = "snowball_all_cloud_water.png"
plt.savefig(output_dir + savename, dpi=300, bbox_inches=fixed_bbox)#, bbox_inches="tight")
print("Saved", savename)

if show_YN:
    plt.show()
else:
    plt.close(fig)

# --------------------------------------------------
# 6. Final-year surface albedo change map
# --------------------------------------------------


# Symmetric colour limits around zero
albedo_levels = np.linspace(-1, 1, 21)

fig, ax = plt.subplots(figsize=(8, 5),subplot_kw={"projection": ccrs.Robinson()})

im = dalbedo.plot(
    ax=ax,
    transform=ccrs.PlateCarree(),
    cmap="RdBu",
    levels=albedo_levels,
    add_colorbar=False
)

ax.set_global()
ax.coastlines(linewidth=0.7)
ax.add_feature(cfeature.BORDERS, linewidth=0.3)

ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")

cbar = fig.colorbar(im, ax=ax, orientation="vertical", pad=0.06, shrink=0.75)
cbar.set_label("Surface albedo change", fontsize=12)

ax.set_title(f"Change in surface albedo after {simulation_years} years", fontsize=14)

savename = "snowball_all_albedo.png"
plt.savefig(output_dir + savename, dpi=300, bbox_inches=fixed_bbox)#, bbox_inches="tight")

print("Saved", savename)

if show_YN:
    plt.show()  
else:
    plt.close(fig)

# --------------------------------------------------
# 7. Global mean temperature versus time
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 5))

ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

ax.plot(time, global_temperature.values, color="C1", label=plotdata)

ax.set_xlabel("Time [yr]", fontsize=12)
ax.set_ylabel(r"Temperature [$^\circ$C]", fontsize=12)
ax.set_title("Global mean surface temperature", fontsize=14)

ax.grid(True, alpha=0.3, linestyle="--")
ax.legend()

ax.xaxis.set_major_locator(MaxNLocator(integer=True))
plt.tight_layout()

savename = "snowball_all_global_temperature.png"
plt.savefig(output_dir + savename, dpi=300, bbox_inches="tight")

print("Saved", savename)

if show_YN:
    plt.show()
else:
    plt.close(fig)

# --------------------------------------------------
# 8. Gregory plot
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 5))

ax.scatter(dT, dN, color="C2", label= "MPIOM -1.5$^\circ$C pot. temp. & 5m sea ice everywhere, \nECHAM 5m sea ice everywhere, JSBACH 95% snow cover")

# Linear Gregory fit
slope1, intercept1 = np.polyfit(dT, dN, 1)
slope2, intercept2 = np.polyfit(dT[2:], dN[2:], 1)

print("T_infty1 =", -    intercept1/slope1)
print("T_infty2 =", -    intercept2/slope2)

xfit = np.linspace(min(min(dT),-97), max(dT), 100)
ax.plot(xfit, slope1 * xfit + intercept1, color="gray", linestyle="--", label="Linear fit (all points)")
ax.plot(xfit, slope2 * xfit + intercept2, color="black", linestyle="--", label="Linear fit (neglecting first 3 points)")

ax.set_xlabel(r"Global mean temperature change, [$^\circ$C]", fontsize=12)
ax.set_ylabel(r"Imbalance change, [W m$^{-2}$]", fontsize=12)
ax.set_title("Gregory plot", fontsize=14)

ax.set_xlim(min(min(dT),-97)-1, 0)
ax.set_ylim(min(dN)-1, 0)

ax.grid(True, alpha=0.3, linestyle="--")
ax.legend(fontsize=10)

plt.tight_layout()

savename = "snowball_all_gregory.png"
plt.savefig(output_dir + savename, dpi=300, bbox_inches="tight")

print("Saved", savename)

if show_YN:
    plt.show()
else:
    plt.close(fig)

# --------------------------------------------------
# Close datasets
# --------------------------------------------------

ds_spatial.close()
ds_global.close()

print("All plots saved in:", output_dir)

