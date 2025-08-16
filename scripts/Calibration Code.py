import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# Constants
h = 6.62607015e-34  # Planck constant (J·s)
c = 299792458       # Speed of light (m/s)
k = 1.380649e-23    # Boltzmann constant (J/K)

# Filament radius (approximate) and sensor distance (in meters)
r = 0.0005        # filament radius (0.5 mm) — adjust if you have a better estimate
r_prime = 0.447   # sensor distance (44.7 cm) — update to your measured distance

# Load data
data = pd.read_csv('IA.csv')

# Convert nanometers to meters
wavelengths = data['Nanometers'].values * 1e-9
intensity_measured = data['Avg'].values

# Add small offset to avoid zeros in intensity for fitting stability
intensity_measured = intensity_measured + 1e-15

# Plot raw intensity data for visual check
plt.figure(figsize=(8,5))
plt.plot(data['Nanometers'], intensity_measured, label='Measured Intensity (arb. units)')
plt.xlabel('Wavelength (nm)')
plt.ylabel('Intensity (arb. units)')
plt.title('Raw Incandescent Bulb Intensity Data')
plt.legend()
plt.show()

# Planck's law function for spectral irradiance (unnormalized)
def planck_law(lam, T, scale):
    numerator = 2 * np.pi * h * c**2 / lam**5
    denominator = np.exp(h * c / (lam * k * T)) - 1
    irradiance = scale * numerator / denominator * (r / r_prime)**2
    return irradiance

# Initial guess for fitting: temperature in Kelvin, scale factor
initial_guess = [2700, 1e-6]

# Bounds for the parameters: temperature between 1500 K and 3500 K, scale between 1e-12 and 0.1
param_bounds = ([1500, 1e-12], [3500, 1e-1])

# Perform curve fitting with bounds and increased max function evaluations
params, covariance = curve_fit(
    planck_law,
    wavelengths,
    intensity_measured,
    p0=initial_guess,
    bounds=param_bounds,
    maxfev=10000
)

T_fit, scale_fit = params
print(f"Fitted filament temperature: {T_fit:.1f} K")
print(f"Fitted scale factor: {scale_fit:e}")

# Calculate theoretical spectral irradiance using fitted parameters
theory_irradiance = planck_law(wavelengths, T_fit, scale_fit)

# Calculate calibration factor C(λ)
calibration_factor_lambda = theory_irradiance / intensity_measured

# Average calibration factor over the valid wavelength range (e.g., 400-800 nm)
valid_range = (data['Nanometers'] >= 400) & (data['Nanometers'] <= 800)
C_avg = np.mean(calibration_factor_lambda[valid_range])
print(f"Average calibration factor: {C_avg:e}")

# Calibrated spectral irradiance
calibrated_irradiance = C_avg * intensity_measured

# Save calibrated data to CSV
output = pd.DataFrame({
    'Nanometers': data['Nanometers'],
    'Calibrated_Irradiance_W_per_cm2_per_nm': calibrated_irradiance
})
output.to_csv('incandescent_calibrated.csv', index=False)

# Plot measured, theoretical, and calibrated spectral irradiance
plt.figure(figsize=(8,5))
plt.plot(data['Nanometers'], intensity_measured, label='Measured Intensity (arb. units)')
plt.plot(data['Nanometers'], theory_irradiance, label='Planck Fit (Theory)')
plt.plot(data['Nanometers'], calibrated_irradiance, label='Calibrated Irradiance')
plt.xlabel('Wavelength (nm)')
plt.ylabel('Intensity / Irradiance')
plt.title('Incandescent Bulb Spectral Data')
plt.legend()
plt.show()
