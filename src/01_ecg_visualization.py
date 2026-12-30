import wfdb
import numpy as np
import matplotlib.pyplot as plt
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

# 3. Extract signal parameters
ecg = record.p_signal[:, 0]
fs = record.fs

# 4. Display signal information
print("Sampling frequency:", fs, "Hz")
print("Number of samples:", len(ecg))
print("Duration:", len(ecg) / fs, "s")
print("Channel:", record.sig_name[0])
print("Amplitude units:", record.units[0])

# 5. Create time vector
time = np.arange(len(ecg)) / fs

# 6. Plot original ECG signal
plt.figure(figsize=(12, 4))

plt.plot(
    time,
    ecg,
    color='navy',
    linewidth=1
)

plt.title('Original ECG Signal - MIT-BIH Record 100')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude (' + record.units[0] + ')')
plt.grid(True)
plt.tight_layout()

# Save original ECG plot
plt.savefig(
    results_dir / "01_original_ecg.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 7. Display the first two seconds
duration_zoom = 2
samples_zoom = int(duration_zoom * fs)

plt.figure(figsize=(12, 4))

plt.plot(
    time[:samples_zoom],
    ecg[:samples_zoom],
    color='navy',
    linewidth=1.5
)

plt.title('ECG Signal - First 2 Seconds')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude (' + record.units[0] + ')')
plt.grid(True)
plt.tight_layout()

# Save zoomed ECG plot
plt.savefig(
    results_dir / "02_ecg_zoom.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 8. Confirm results
print("\nFigures saved successfully in:")
print(results_dir)