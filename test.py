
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


ctrl_file = "data/piControl-CR-course_echam6_BOT_20yr_global_mean.nc"

# --------------------------------------------------
# Load data
# --------------------------------------------------

ds_ctrl = xr.open_dataset(ctrl_file)

print(ds_ctrl["srad0d"])

#print(ds_ctrl)
#print(ds_ctrl.attrs)  

for var in ds_ctrl.variables:
    if "solar" in var.lower() or "srad" in var.lower():
        print(var, ds_ctrl[var].attrs)
