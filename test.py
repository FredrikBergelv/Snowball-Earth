import xarray as xr
import numpy as np


ds = xr.open_dataset("data/ATM_1890-1899_mean.nc")
ds = xr.open_dataset("data/ATM_mean_ctrl.nc")

for name in ds.data_vars:
    if name.startswith("var") and ds[name].ndim == 4:
        print(name, ds[name].dims, ds[name].attrs)
