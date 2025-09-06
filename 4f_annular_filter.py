#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 13 14:53:10 2025

@author: arturoramirez
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 27 16:38:37 2025

@author: arturoramirez
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import fft2, ifft2, fftshift, ifftshift
from PIL import Image, ImageDraw, ImageFont

# Try loading a system font
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Verdana Bold.ttf", 100)
except IOError:
    print("TrueType font not found, please specify the correct path.")

# Define grid size and spatial coordinates
N = 250  # Grid resolution
x = np.linspace(-3.5, 3.5, N)
y = np.linspace(-3.5, 3.5, N)
X, Y = np.meshgrid(x, y)
r = np.sqrt(X**2 + Y**2)

# Define Gaussian beam parameters
w0 = 2  # Beam waist
I_gaussian = np.exp(-2 * (r / w0)**2)  # Initial beam intensity

# Create number stencil (e.g., "7")
stencil_img = Image.new('L', (N, N), color=255)
draw = ImageDraw.Draw(stencil_img)
text = "4"
text_size = draw.textbbox((0, 0), text, font=font)
text_width = text_size[2] - text_size[0]
text_height = text_size[3] - text_size[1]
text_position = ((N - text_width) // 2, (N - text_height) // 2.9)
draw.text(text_position, text, font=font, fill=0)

# Convert to NumPy array and threshold into binary mask
stencil_binary = np.array(stencil_img) < 128
stencil_binary = stencil_binary.astype(float)

# Apply stencil to Gaussian beam
I_stenciled = I_gaussian * stencil_binary

# First Fourier Transform (After First Lens)
F_beam = fftshift(fft2(I_stenciled))
M_fourier = np.abs(F_beam)

# Create Annular Filter in Fourier Plane
inner_radius = 3
outer_radius = 40

Y_indices, X_indices = np.ogrid[:N, :N]
center = (N // 2, N // 2)
distance_from_center = np.sqrt((X_indices - center[0])**2 + (Y_indices - center[1])**2)

annular_mask = np.logical_and(distance_from_center >= inner_radius, distance_from_center <= outer_radius).astype(float)

# Apply Annular Mask in Fourier Domain
F_filtered = F_beam * annular_mask
M_filtered = np.abs(F_filtered)

# Second Fourier Transform (After Second Lens)
I_final = np.abs(ifft2(ifftshift(F_filtered)))**2
I_final_squared = I_final ** 2

# Plot results
fig, axes = plt.subplots(3, 3, figsize=(15, 15))

axes[0, 0].imshow(I_gaussian, cmap='inferno')
axes[0, 0].set_title("Initial Gaussian Beam")

axes[0, 1].imshow(stencil_binary, cmap='gray')
axes[0, 1].set_title("Number Stencil")

axes[0, 2].imshow(I_stenciled, cmap='inferno')
axes[0, 2].set_title("Gaussian Through Stencil")

axes[1, 0].imshow(np.log1p(M_fourier), cmap='inferno')
axes[1, 0].set_title("Fourier Plane (After First Lens)")

axes[1, 1].imshow(annular_mask, cmap='gray')
axes[1, 1].set_title("Annular Filter Mask")

axes[1, 2].imshow(I_final, cmap='inferno')
axes[1, 2].set_title("Final Image After Second Lens")

axes[2, 1].imshow(I_final_squared, cmap='inferno')
axes[2, 1].set_title("Final Image Squared Intensity")

plt.tight_layout()
plt.show()