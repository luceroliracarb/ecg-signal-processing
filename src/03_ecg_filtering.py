import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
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
time = np.arange(len(ecg)) / fs

# 3. Filter parameters
lowcut = 0.5
highcut = 40
order = 4

# 4. Butterworth bandpass filter design
sos = butter(
    order,
    [lowcut, highcut],
    btype='bandpass',
    fs=fs,
    output='sos'
)

# 5. Apply zero-phase filtering
ecg_filtered = sosfiltfilt(sos, ecg)

# 6. Compare original and filtered signals
fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 7),
    sharex=True,
    sharey=True
)

axes[0].plot(time, ecg, color='navy')
axes[0].set_title('Original ECG Signal')
axes[0].set_ylabel('Amplitude (mV)')
axes[0].grid(True)

axes[1].plot(time, ecg_filtered, color='darkgreen')
axes[1].set_title('Filtered ECG Signal - Butterworth 0.5-40 Hz')
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('Amplitude (mV)')
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    results_dir / "04_ecg_filtering.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 7. Display filter parameters
print("Filter type: Butterworth bandpass")
print("Design order:", order)
print("Lower cutoff:", lowcut, "Hz")
print("Upper cutoff:", highcut, "Hz")