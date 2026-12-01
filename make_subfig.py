#!/usr/bin/env python3
"""
@author: Fredrik Bergelv
"""

import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


# --------------------------------------------------
# Settings
# --------------------------------------------------

plot_dir = "plots/"
output_dir = "plots/"

output_name = "snowball_subfig_maps.png"

# Images in order
images = [
    "snowball_all_sea_ice.png",
    "snowball_all_temperature.png",
    "snowball_all_snow.png",
    "snowball_all_cloud_water.png"
]

# Figure settings
figsize = (10, 7)
dpi = 300

# Subfigure labels
labels = ["(a)", "(b)", "(c)", "(d)"]

# Font settings
label_fontsize = 12
label_fontweight = "bold"

# Position of labels within each image
label_x = 0.023
label_y = 0.96+0.03


# --------------------------------------------------
# Open images
# --------------------------------------------------

image_data = []

for image in images:
    image_path = os.path.join(plot_dir, image)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Could not find image: {image_path}")

    image_data.append(mpimg.imread(image_path))


# --------------------------------------------------
# Create figure
# --------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=figsize)

axes = axes.flatten()


# --------------------------------------------------
# Plot subfigures
# --------------------------------------------------

for i, ax in enumerate(axes):

    ax.imshow(image_data[i])

    ax.axis("off")

    ax.text(
        label_x,
        label_y,
        labels[i],
        transform=ax.transAxes,
        fontsize=label_fontsize,
        fontweight=label_fontweight,
        ha="left",
        va="bottom",
        color="black",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=2)
        )


# --------------------------------------------------
# Adjust layout
# --------------------------------------------------

plt.subplots_adjust(
    left=0.02,
    right=0.98,
    bottom=0.02,
    top=0.98,
    wspace=0.,
    hspace=-0.4
    )


# --------------------------------------------------
# Save figure
# --------------------------------------------------

savename = os.path.join(output_dir, output_name)

plt.savefig(savename, dpi=dpi, bbox_inches="tight", pad_inches=0)

print("Saved", savename)

plt.show()
plt.close(fig)

