import wfdb
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Results directory
results_dir = Path(__file__).resolve().parents[1] / "results"
results_dir.mkdir(parents=True, exist_ok=True)

# 2. Load ECG signal
record = wfdb.rdrecord(
    '100',
    pn_dir='mitdb',
    sampto=3600,
    channels=[0]
)

ecg = record.p_signal[:, 0]
fs = record.fs
N = len(ecg)

# 3. Remove DC offset
ecg_centered = ecg - np.mean(ecg)

# 4. Apply Hann window
window = np.hanning(N)
ecg_windowed = ecg_centered * window

# 5. Compute one-sided FFT
fft_signal = np.fft.rfft(ecg_windowed)
frequencies = np.fft.rfftfreq(N, d=1/fs)

# 6. Calculate amplitude spectrum
amplitude = np.abs(fft_signal) / np.sum(window)

if N % 2 == 0:
    amplitude[1:-1] *= 2
else:
    amplitude[1:] *= 2

# 7. Plot frequency spectrum
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

axes[0].semilogy(
    frequencies,
    np.maximum(amplitude, 1e-7),
    color='navy'
)

axes[0].set_title('ECG Frequency Spectrum')
axes[0].set_xlabel('Frequency (Hz)')
axes[0].set_ylabel('Amplitude (mV)')
axes[0].set_xlim(0, fs / 2)
axes[0].grid(True)

# 8. Low-frequency spectrum
axes[1].plot(
    frequencies,
    amplitude,
    color='darkred'
)

axes[1].set_title('ECG Frequency Spectrum - 0 to 40 Hz')
axes[1].set_xlabel('Frequency (Hz)')
axes[1].set_ylabel('Amplitude (mV)')
axes[1].set_xlim(0, 40)
axes[1].grid(True)

plt.tight_layout()

# 9. Save results
plt.savefig(
    results_dir / "03_frequency_spectrum.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 10. Display frequency parameters
print("Sampling frequency:", fs, "Hz")
print("Nyquist frequency:", fs / 2, "Hz")
print("Frequency resolution:", fs / N, "Hz")