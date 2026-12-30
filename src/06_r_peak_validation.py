import wfdb
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from scipy.signal import butter, sosfiltfilt, find_peaks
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

detected_peaks, _ = find_peaks(
    ecg_filtered,
    distance=int(0.25 * fs),
    prominence=0.5
)


# 5. Load reference annotations

annotation = wfdb.rdann(
    '100',
    'atr',
    pn_dir='mitdb',
    sampto=len(ecg)
)

beat_labels = [
    'N', 'L', 'R', 'B',
    'A', 'a', 'J', 'S',
    'V', 'r', 'F', 'e',
    'j', 'n', 'E', '/',
    'f', 'Q', '?'
]

beat_mask = np.isin(
    annotation.symbol,
    beat_labels
)

reference_peaks = annotation.sample[beat_mask]

reference_symbols = np.array(
    annotation.symbol
)[beat_mask]

# Restrict annotations to the analyzed segment

valid = (
    (reference_peaks >= 0) &
    (reference_peaks < len(ecg))
)

reference_peaks = reference_peaks[valid]
reference_symbols = reference_symbols[valid]


# 6. Set matching tolerance

tolerance_ms = 100

tolerance_samples = int(
    tolerance_ms * fs / 1000
)


# 7. Match detected and reference peaks

matched_reference = []
matched_detected = []
matched_symbols = []

false_positives = []
false_negatives = []

i = 0
j = 0

while i < len(reference_peaks) and j < len(detected_peaks):

    ref = reference_peaks[i]
    det = detected_peaks[j]

    difference = det - ref

    if abs(difference) <= tolerance_samples:

        matched_reference.append(ref)
        matched_detected.append(det)
        matched_symbols.append(reference_symbols[i])

        i += 1
        j += 1

    elif difference < -tolerance_samples:

        false_positives.append(det)
        j += 1

    else:

        false_negatives.append(ref)
        i += 1


# Include remaining unmatched peaks

false_negatives.extend(reference_peaks[i:])
false_positives.extend(detected_peaks[j:])

matched_reference = np.array(
    matched_reference, dtype=int
)

matched_detected = np.array(
    matched_detected, dtype=int
)

false_positives = np.array(
    false_positives, dtype=int
)

false_negatives = np.array(
    false_negatives, dtype=int
)


# 8. Calculate performance metrics

TP = len(matched_reference)
FP = len(false_positives)
FN = len(false_negatives)

sensitivity = (
    TP / (TP + FN)
    if TP + FN > 0 else np.nan
)

ppv = (
    TP / (TP + FP)
    if TP + FP > 0 else np.nan
)

f1_score = (
    2 * TP / (2 * TP + FP + FN)
    if 2 * TP + FP + FN > 0 else np.nan
)


# 9. Calculate temporal error

timing_error_ms = (
    (matched_detected - matched_reference)
    / fs * 1000
)

absolute_error_ms = np.abs(
    timing_error_ms
)

mae = (
    np.mean(absolute_error_ms)
    if TP > 0 else np.nan
)

max_error = (
    np.max(absolute_error_ms)
    if TP > 0 else np.nan
)


# 10. Print validation results

print("R-PEAK DETECTION VALIDATION")
print("--------------------------------")

print("Reference beats:", len(reference_peaks))
print("Detected peaks:", len(detected_peaks))

print("Matching tolerance:", tolerance_ms, "ms")

print("\nDetection results:")

print("True positives:", TP)
print("False positives:", FP)
print("False negatives:", FN)

print("\nPerformance metrics:")

print(f"Sensitivity: {sensitivity * 100:.2f}%")
print(f"Positive predictive value: {ppv * 100:.2f}%")
print(f"F1-score: {f1_score * 100:.2f}%")

print(f"\nMean absolute timing error: {mae:.3f} ms")
print(f"Maximum absolute timing error: {max_error:.3f} ms")


# 11. Print reference beat types

print("\nReference beat types:")

symbols, counts = np.unique(
    reference_symbols,
    return_counts=True
)

for symbol, count in zip(symbols, counts):

    print(symbol, ":", count)


# 12. Plot validation results

plt.figure(figsize=(13, 5))

plt.plot(
    time,
    ecg_filtered,
    color='darkgreen',
    linewidth=1,
    label='Filtered ECG'
)

plt.scatter(
    reference_peaks / fs,
    ecg_filtered[reference_peaks],
    facecolors='none',
    edgecolors='blue',
    s=120,
    linewidths=1.5,
    label='Reference annotations',
    zorder=4
)

plt.scatter(
    matched_detected / fs,
    ecg_filtered[matched_detected],
    color='red',
    s=25,
    label='Correct detections',
    zorder=5
)

if FP > 0:

    plt.scatter(
        false_positives / fs,
        ecg_filtered[false_positives],
        color='orange',
        marker='x',
        s=80,
        label='False positives'
    )

if FN > 0:

    plt.scatter(
        false_negatives / fs,
        ecg_filtered[false_negatives],
        color='purple',
        marker='x',
        s=80,
        label='False negatives'
    )

plt.title('R-Peak Detection vs Reference Annotations')

plt.xlabel('Time (s)')
plt.ylabel('Amplitude (mV)')

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    results_dir / "08_r_peak_validation.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# 13. Export matched peaks

comparison_df = pd.DataFrame({

    'Reference_sample': matched_reference,

    'Detected_sample': matched_detected,

    'Reference_time_s': matched_reference / fs,

    'Detected_time_s': matched_detected / fs,

    'Beat_type': matched_symbols,

    'Timing_error_ms': timing_error_ms,

    'Absolute_error_ms': absolute_error_ms

})

comparison_df.to_csv(
    results_dir / "r_peak_comparison.csv",
    index=False
)

print("\nMatched peaks:")
print(comparison_df.round(3).to_string(index=False))


# 14. Export performance metrics

metrics_df = pd.DataFrame([{

    'Record': '100',

    'Duration_s': len(ecg) / fs,

    'Tolerance_ms': tolerance_ms,

    'Reference_beats': len(reference_peaks),

    'Detected_peaks': len(detected_peaks),

    'True_positives': TP,

    'False_positives': FP,

    'False_negatives': FN,

    'Sensitivity_percent': sensitivity * 100,

    'PPV_percent': ppv * 100,

    'F1_score_percent': f1_score * 100,

    'MAE_ms': mae,

    'Maximum_error_ms': max_error

}])

metrics_df.to_csv(
    results_dir / "detection_metrics.csv",
    index=False
)

print("\nResults saved successfully in:")

print(results_dir)

print(comparison_df[['Reference_time_s', 'Beat_type']].to_string(index=False))