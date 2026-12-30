import wfdb
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from scipy.signal import butter, sosfiltfilt, find_peaks
from pathlib import Path


# 1. Results directory

results_dir = Path(__file__).resolve().parents[1] / "results"
results_dir.mkdir(parents=True, exist_ok=True)


# 2. Load ECG signal from PhysioNet

record = wfdb.rdrecord(
    '100',
    pn_dir='mitdb',
    sampto=3600,
    channels=[0]
)

ecg = record.p_signal[:, 0]
fs = record.fs

time = np.arange(len(ecg)) / fs


# 3. Apply Butterworth bandpass filter

sos = butter(
    4,
    [0.5, 40],
    btype='bandpass',
    fs=fs,
    output='sos'
)

ecg_filtered = sosfiltfilt(sos, ecg)


# 4. Detect R-peaks

minimum_distance = int(0.25 * fs)
minimum_prominence = 0.5

r_peaks, properties = find_peaks(
    ecg_filtered,
    distance=minimum_distance,
    prominence=minimum_prominence
)

r_peak_times = time[r_peaks]


# 5. Calculate RR intervals and heart rate

if len(r_peaks) < 2:
    raise ValueError("Not enough R-peaks detected.")

rr_intervals = np.diff(r_peaks) / fs

instantaneous_hr = 60 / rr_intervals

mean_rr = np.mean(rr_intervals)

estimated_hr = 60 / mean_rr


# 6. Display results

print("ECG R-Peak Detection")
print("----------------------------")

print("Sampling frequency:", fs, "Hz")

print("Detected R-peaks:", len(r_peaks))

print("RR intervals:", len(rr_intervals))

print(f"Mean RR interval: {mean_rr:.4f} s")

print(f"Estimated heart rate: {estimated_hr:.2f} bpm")

print("\nR-peak locations (seconds):")

print(np.round(r_peak_times, 3))


# 7. Plot detected R-peaks

plt.figure(figsize=(12, 4))

plt.plot(
    time,
    ecg_filtered,
    color='darkgreen',
    linewidth=1,
    label='Filtered ECG'
)

plt.scatter(
    r_peak_times,
    ecg_filtered[r_peaks],
    color='red',
    s=35,
    zorder=3,
    label='Detected R-peaks'
)

plt.title(
    f'ECG R-Peak Detection | '
    f'Estimated HR: {estimated_hr:.2f} bpm'
)

plt.xlabel('Time (s)')
plt.ylabel('Amplitude (mV)')

plt.legend()
plt.grid(alpha=0.4)
plt.tight_layout()

plt.savefig(
    results_dir / "06_r_peak_detection.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# 8. Plot RR intervals and instantaneous heart rate

fig, ax = plt.subplots(2, 1, figsize=(12, 7))

ax[0].plot(
    r_peak_times[1:],
    rr_intervals,
    marker='o',
    color='navy'
)

ax[0].axhline(
    mean_rr,
    color='red',
    linestyle='--',
    label='Mean RR'
)

ax[0].set_title('RR Interval Analysis')
ax[0].set_xlabel('Time (s)')
ax[0].set_ylabel('RR interval (s)')
ax[0].legend()
ax[0].grid(alpha=0.4)


ax[1].plot(
    r_peak_times[1:],
    instantaneous_hr,
    marker='o',
    color='darkgreen'
)

ax[1].set_title('Instantaneous Heart Rate')
ax[1].set_xlabel('Time (s)')
ax[1].set_ylabel('Heart rate (bpm)')
ax[1].grid(alpha=0.4)

plt.tight_layout()

plt.savefig(
    results_dir / "07_rr_heart_rate.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# 9. Export R-peak information

peaks_df = pd.DataFrame({
    'R_peak_sample': r_peaks,
    'R_peak_time_s': r_peak_times,
    'Amplitude_mV': ecg_filtered[r_peaks]
})

peaks_df.to_csv(
    results_dir / "r_peaks.csv",
    index=False
)


# 10. Export RR intervals and heart rate

rr_df = pd.DataFrame({
    'Time_s': r_peak_times[1:],
    'RR_interval_s': rr_intervals,
    'Heart_rate_bpm': instantaneous_hr
})

rr_df.to_csv(
    results_dir / "rr_intervals_heart_rate.csv",
    index=False
)

print("\nResults saved successfully in:")

print(results_dir)