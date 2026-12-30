import wfdb
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.signal import butter, sosfiltfilt, periodogram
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

# 3. Apply Butterworth bandpass filter
sos = butter(
    4,
    [0.5, 40],
    btype='bandpass',
    fs=fs,
    output='sos'
)

ecg_filtered = sosfiltfilt(sos, ecg)

# 4. Power spectral density (PSD)
frequencies, psd_original = periodogram(
    ecg,
    fs=fs,
    window='hann'
)

_, psd_filtered = periodogram(
    ecg_filtered,
    fs=fs,
    window='hann'
)

# 5. Evaluate frequency attenuation
df = frequencies[1] - frequencies[0]

for f0 in [60, 120]:

    band = np.abs(frequencies - f0) <= 0.5

    power_original = np.sum(psd_original[band]) * df
    power_filtered = np.sum(psd_filtered[band]) * df

    attenuation_db = 10 * np.log10(
        power_original / power_filtered
    )

    print(f"Attenuation around {f0} Hz: "
          f"{attenuation_db:.2f} dB")

# 6. Plot PSD comparison
plt.figure(figsize=(12, 5))

plt.semilogy(
    frequencies,
    np.maximum(psd_original, 1e-15),
    label='Original ECG',
    color='navy'
)

plt.semilogy(
    frequencies,
    np.maximum(psd_filtered, 1e-15),
    label='Filtered ECG',
    color='darkgreen'
)

plt.axvline(60, color='red', linestyle='--', label='60 Hz')
plt.axvline(120, color='orange', linestyle='--', label='120 Hz')

plt.title('Power Spectral Density Before and After Filtering')
plt.xlabel('Frequency (Hz)')
plt.ylabel('PSD (mV²/Hz)')
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    results_dir / "05_filter_evaluation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 7. Load reference annotations
annotation = wfdb.rdann(
    '100',
    'atr',
    pn_dir='mitdb',
    sampto=len(ecg)
)

beat_labels = [
    'N', 'L', 'R', 'B', 'A', 'a', 'J', 'S',
    'V', 'r', 'F', 'e', 'j', 'n', 'E', '/',
    'f', 'Q'
]

reference_beats = annotation.sample[
    np.isin(annotation.symbol, beat_labels)
]

# 8. Evaluate local QRS characteristics
results = []

window = int(0.08 * fs)
margin = int(0.5 * fs)

for peak in reference_beats:

    if peak < margin or peak >= len(ecg) - margin:
        continue

    start = peak - window
    end = peak + window + 1

    original_qrs = ecg[start:end]
    filtered_qrs = ecg_filtered[start:end]

    original_amplitude = np.ptp(original_qrs)
    filtered_amplitude = np.ptp(filtered_qrs)

    amplitude_change = (
        (filtered_amplitude - original_amplitude)
        / original_amplitude
    ) * 100

    original_peak = start + np.argmax(original_qrs)
    filtered_peak = start + np.argmax(filtered_qrs)

    time_shift = (
        (filtered_peak - original_peak)
        / fs
    ) * 1000

    results.append({
        'Reference_time_s': peak / fs,
        'Original_amplitude_mV': original_amplitude,
        'Filtered_amplitude_mV': filtered_amplitude,
        'Amplitude_change_percent': amplitude_change,
        'Peak_shift_ms': time_shift
    })

# 9. Export evaluation results
df_results = pd.DataFrame(results)

df_results.to_csv(
    results_dir / "qrs_filter_evaluation.csv",
    index=False
)

print("\nQRS evaluation:")
print(df_results.round(3))

print("\nMean absolute peak shift (ms):",
      df_results['Peak_shift_ms'].abs().mean())

print("Mean absolute amplitude change (%):",
      df_results['Amplitude_change_percent'].abs().mean())