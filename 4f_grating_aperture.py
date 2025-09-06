#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May  7 14:01:31 2025

@author: arturoramirez
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import fft2, ifft2, fftshift, ifftshift
from PIL import Image, ImageDraw, ImageFont

# === 1. SETUP ===
N = 250
x = np.linspace(-3.5, 3.5, N)
y = np.linspace(-3.5, 3.5, N)
X, Y = np.meshgrid(x, y)
r = np.sqrt(X**2 + Y**2)

# === 2. GAUSSIAN BEAM ===
w0 = 2
I_gaussian = np.exp(-2 * (r / w0)**2)

# === 3. STENCIL MASK ===
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Verdana Bold.ttf", 100)
except IOError:
    font = ImageFont.load_default()

stencil_img = Image.new('L', (N, N), color=255)
draw = ImageDraw.Draw(stencil_img)
text = "4"
bbox = draw.textbbox((0, 0), text, font=font)
text_width = bbox[2] - bbox[0]
text_height = bbox[3] - bbox[1]
position = ((N - text_width) // 2, (N - text_height) // 2.9)
draw.text(position, text, font=font, fill=0)

stencil_binary = (np.array(stencil_img) < 128).astype(float)
I_stenciled = I_gaussian * stencil_binary

# === 4. FOURIER TRANSFORM (After First Lens) ===
F_beam = fftshift(fft2(I_stenciled))
M_fourier = np.abs(F_beam)

# === 5. COSINE GRATINg MASK IN FOURIER PLANE ===
dx = x[1] - x[0]
fx = np.fft.fftfreq(N, d=dx)
fy = fx
FX, FY = np.meshgrid(np.fft.fftshift(fx), np.fft.fftshift(fy))

#Grating parameters
grating_theta_deg = 45
grating_period = 5

theta = np.deg2rad(grating_theta_deg)
F_rot = FX * np.cos(theta) + FY * np.sin(theta)

# Cosine grating (continuous)
grating_mask = (np.cos(2 * np.pi * F_rot / grating_period) + 1) / 2  # Normalize to 0–1

# === 6. APPLY MASK IN FOURIER DOMAIN ===
F_filtered = F_beam * grating_mask
M_filtered = np.abs(F_filtered)

# === 7. INVERSE FOURIER TRANSFORM (After Second Lens) ===
I_final = np.abs(ifft2(ifftshift(F_filtered)))**2
I_final_squared = I_final**2

# === 8. PLOTTING ===
fig, axes = plt.subplots(3, 3, figsize=(15, 15))

axes[0, 0].imshow(I_gaussian, cmap='inferno')
axes[0, 0].set_title("Initial Gaussian Beam")

axes[0, 1].imshow(stencil_binary, cmap='gray')
axes[0, 1].set_title("Digit Stencil")

axes[0, 2].imshow(I_stenciled, cmap='inferno')
axes[0, 2].set_title("Beam × Stencil")

axes[1, 0].imshow(np.log1p(M_fourier), cmap='inferno')
axes[1, 0].set_title("Fourier Plane (After First Lens)")

axes[1, 1].imshow(grating_mask, cmap='gray')
axes[1, 1].set_title(f"{grating_theta_deg}° Cosine Grating Filter")

axes[1, 2].imshow(np.log1p(M_filtered), cmap='inferno')
axes[1, 2].set_title("Filtered Fourier Spectrum")

axes[2, 1].imshow(I_final, cmap='inferno')
axes[2, 1].set_title("Output After Second Lens")

axes[2, 2].imshow(I_final_squared, cmap='inferno')
axes[2, 2].set_title("Squared Output Intensity")

for ax in axes.flatten():
    ax.axis("off")

plt.tight_layout()
plt.show()