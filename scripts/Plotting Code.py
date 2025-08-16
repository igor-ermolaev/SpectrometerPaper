import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Optional: Better looking plots
sns.set(style="whitegrid")

# Load your CSV file
df = pd.read_csv("C.csv")

# Get wavelength range from your data
min_nm = int(df["Nanometers"].min())
max_nm = int(df["Nanometers"].max())

# Function to convert wavelength to RGB
def wavelength_to_rgb(wavelength):
    gamma = 0.8
    intensity_max = 255
    factor = 0.0
    R = G = B = 0

    if 380 <= wavelength < 440:
        R = -(wavelength - 440) / (440 - 380)
        G = 0.0
        B = 1.0
    elif 440 <= wavelength < 490:
        R = 0.0
        G = (wavelength - 440) / (490 - 440)
        B = 1.0
    elif 490 <= wavelength < 510:
        R = 0.0
        G = 1.0
        B = -(wavelength - 510) / (510 - 490)
    elif 510 <= wavelength < 580:
        R = (wavelength - 510) / (580 - 510)
        G = 1.0
        B = 0.0
    elif 580 <= wavelength < 645:
        R = 1.0
        G = -(wavelength - 645) / (645 - 580)
        B = 0.0
    elif 645 <= wavelength <= 780:
        R = 1.0
        G = 0.0
        B = 0.0

    # Intensity corrections
    if 380 <= wavelength < 420:
        factor = 0.3 + 0.7 * (wavelength - 380) / (420 - 380)
    elif 420 <= wavelength < 645:
        factor = 1.0
    elif 645 <= wavelength <= 780:
        factor = 0.3 + 0.7 * (780 - wavelength) / (780 - 645)

    R = round(intensity_max * (R * factor) ** gamma)
    G = round(intensity_max * (G * factor) ** gamma)
    B = round(intensity_max * (B * factor) ** gamma)

    # Convert to matplotlib scale and lighten toward white
    lighten_factor = 0.5  # 0=no change, 1=fully white
    R = (R/255) * (1-lighten_factor) + 1*lighten_factor
    G = (G/255) * (1-lighten_factor) + 1*lighten_factor
    B = (B/255) * (1-lighten_factor) + 1*lighten_factor

    return (R, G, B)

# Create gradient background
gradient = np.zeros((100, max_nm - min_nm, 3))
for i, nm in enumerate(range(min_nm, max_nm)):
    gradient[:, i, :] = wavelength_to_rgb(nm)

plt.figure(figsize=(10, 6))

# Plot background
plt.imshow(gradient, extent=[min_nm, max_nm, 0, df["Avg"].max()*1.1],
           aspect="auto", origin="lower")

# Plot mean line
plt.plot(df["Nanometers"], df["Avg"], color="black", linewidth=1.5, label="Mean Intensity")

# Plot ±1 SD
plt.fill_between(df["Nanometers"],
                 df["Avg"] - df["StDev"],
                 df["Avg"] + df["StDev"],
                 color="black", alpha=0.2, label="±1 SD")

# Labels & title
plt.title("Spectral Intensity vs. Wavelength", fontsize=14)
plt.xlabel("Wavelength (nm)", fontsize=12)
plt.ylabel("Intensity (a.u.)", fontsize=12)
plt.legend()
plt.grid(False)  # keep background clean
plt.tight_layout()
plt.show()
