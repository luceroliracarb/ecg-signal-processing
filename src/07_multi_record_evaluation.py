import wfdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, find_peaks
from pathlib import Path


# 1. Results directory

results_dir = Path(__file__).resolve().parents[1] / "results"
results_dir.mkdir(parents=True, exist_ok=True)


# 2. Evaluation parameters

records = [
    '100', '101', '105', '106',
    '109', '114', '200'
]

lowcut = 0.5
highcut = 40
filter_order = 4

minimum_distance_s = 0.25
minimum_prominence = 0.5

tolerance_ms = 100

beat_labels = [
    'N', 'L', 'R', 'B', 'A',
    'a', 'J', 'S', 'V', 'r',
    'F', 'e', 'j', 'n', 'E',
    '/', 'f', 'Q', '?'
]


# 3. Peak matching function

def match_peaks(reference, detected, tolerance):

    matched_reference = []
    matched_detected = []

    i = 0
    j = 0

    while i < len(reference) and j < len(detected):

        difference = detected[j] - reference[i]

        if abs(difference) <= tolerance:

            matched_reference.append(reference[i])
            matched_detected.append(detected[j])

            i += 1
            j += 1

        elif difference < -tolerance:

            j += 1

        else:

            i += 1

    matched_reference = np.array(
        matched_reference, dtype=int
    )

    matched_detected = np.array(
        matched_detected, dtype=int
    )

    TP = len(matched_reference)
    FP = len(detected) - TP
    FN = len(reference) - TP

    return (
        TP, FP, FN,
        matched_reference,
        matched_detected
    )


# 4. Performance metrics function

def calculate_metrics(TP, FP, FN):

    sensitivity = (
        TP / (TP + FN)
        if TP + FN > 0 else np.nan
    )

    ppv = (
        TP / (TP + FP)
        if TP + FP > 0 else np.nan
    )

    f1 = (
        2 * TP / (2 * TP + FP + FN)
        if 2 * TP + FP + FN > 0 else np.nan
    )

    return (
        sensitivity * 100,
        ppv * 100,
        f1 * 100
    )


# 5. Evaluate a complete ECG record

def evaluate_record(record_name):

    print(f"\nProcessing record {record_name}...")

    # Select MLII channel automatically

    header = wfdb.rdheader(
        record_name,
        pn_dir='mitdb'
    )

    channel = header.sig_name.index('MLII')

    # Load complete recording

    record = wfdb.rdrecord(
        record_name,
        pn_dir='mitdb',
        channels=[channel]
    )

    ecg = record.p_signal[:, 0]
    fs = record.fs

    if not np.all(np.isfinite(ecg)):
        raise ValueError(
            f"Missing samples in record {record_name}"
        )

    duration = len(ecg) / fs

    # Filter ECG signal

    sos = butter(
        filter_order,
        [lowcut, highcut],
        btype='bandpass',
        fs=fs,
        output='sos'
    )

    filtered = sosfiltfilt(sos, ecg)

    # Detect R-peaks

    detected_peaks, _ = find_peaks(
        filtered,
        distance=int(minimum_distance_s * fs),
        prominence=minimum_prominence
    )

    # Load reference annotations

    annotation = wfdb.rdann(
        record_name,
        'atr',
        pn_dir='mitdb'
    )

    beat_mask = np.isin(
        annotation.symbol,
        beat_labels
    )

    reference_peaks = annotation.sample[beat_mask]

    reference_peaks = reference_peaks[
        (reference_peaks >= 0) &
        (reference_peaks < len(ecg))
    ]

    # Match peaks

    tolerance_samples = int(
        tolerance_ms * fs / 1000
    )

    TP, FP, FN, ref, det = match_peaks(
        reference_peaks,
        detected_peaks,
        tolerance_samples
    )

    # Calculate detection metrics

    sensitivity, ppv, f1 = calculate_metrics(
        TP, FP, FN
    )

    # Calculate absolute temporal error

    errors_ms = np.abs(
        (det - ref) / fs * 1000
    )

    mae = (
        np.mean(errors_ms)
        if TP > 0 else np.nan
    )

    print(f"Reference beats: {len(reference_peaks)}")
    print(f"Detected peaks: {len(detected_peaks)}")
    print(f"Sensitivity: {sensitivity:.2f}%")
    print(f"PPV: {ppv:.2f}%")
    print(f"F1-score: {f1:.2f}%")

    return {

        'Record': record_name,

        'Group': (
            'Development'
            if record_name == '100'
            else 'Test'
        ),

        'Channel': record.sig_name[0],

        'Duration_min': duration / 60,

        'Reference_beats': len(reference_peaks),

        'Detected_peaks': len(detected_peaks),

        'TP': TP,
        'FP': FP,
        'FN': FN,

        'Sensitivity_percent': sensitivity,

        'PPV_percent': ppv,

        'F1_score_percent': f1,

        'MAE_ms': mae

    }, errors_ms


# 6. Process all ECG records

results = []
test_errors = []

for record_name in records:

    result, errors = evaluate_record(
        record_name
    )

    results.append(result)

    if record_name != '100':

        test_errors.extend(errors)


# 7. Create results table

results_df = pd.DataFrame(results)

results_df.to_csv(
    results_dir / "multi_record_metrics.csv",
    index=False
)

display_columns = [
    'Record',
    'TP',
    'FP',
    'FN',
    'Sensitivity_percent',
    'PPV_percent',
    'F1_score_percent'
]

print("\nMULTI-RECORD EVALUATION")
print("--------------------------------")

print(
    results_df[display_columns]
    .round(2)
    .to_string(index=False)
)


# 8. Aggregate test-set performance

test_df = results_df[
    results_df['Group'] == 'Test'
]

total_TP = test_df['TP'].sum()
total_FP = test_df['FP'].sum()
total_FN = test_df['FN'].sum()

sensitivity, ppv, f1 = calculate_metrics(
    total_TP,
    total_FP,
    total_FN
)

overall_mae = (
    np.mean(test_errors)
    if len(test_errors) > 0
    else np.nan
)

summary_df = pd.DataFrame([{

    'Test_records': len(test_df),

    'Duration_min': test_df['Duration_min'].sum(),

    'Reference_beats': test_df['Reference_beats'].sum(),

    'TP': total_TP,
    'FP': total_FP,
    'FN': total_FN,

    'Sensitivity_percent': sensitivity,

    'PPV_percent': ppv,

    'F1_score_percent': f1,

    'MAE_ms': overall_mae

}])

summary_df.to_csv(
    results_dir / "test_set_summary.csv",
    index=False
)

print("\nTEST SET PERFORMANCE")
print("--------------------------------")

print(
    summary_df.iloc[0]
    .to_string()
)


# 9. Plot performance comparison

x = np.arange(len(results_df))
width = 0.25

plt.figure(figsize=(12, 6))

plt.bar(
    x - width,
    results_df['Sensitivity_percent'],
    width,
    label='Sensitivity',
    color='royalblue'
)

plt.bar(
    x,
    results_df['PPV_percent'],
    width,
    label='PPV',
    color='seagreen'
)

plt.bar(
    x + width,
    results_df['F1_score_percent'],
    width,
    label='F1-score',
    color='darkorange'
)

plt.xticks(x, results_df['Record'])

plt.xlabel('MIT-BIH Record')
plt.ylabel('Performance (%)')
plt.title('ECG Detection Performance Across Records')

plt.ylim(0, 105)
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()

plt.savefig(
    results_dir / "09_multi_record_performance.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# 10. Plot temporal error

plt.figure(figsize=(10, 4))

plt.bar(
    results_df['Record'],
    results_df['MAE_ms'],
    color='steelblue'
)

plt.xlabel('MIT-BIH Record')
plt.ylabel('Mean Absolute Error (ms)')

plt.title('R-Peak Detection Timing Error')

plt.grid(axis='y', alpha=0.3)
plt.tight_layout()

plt.savefig(
    results_dir / "10_timing_error.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("\nResults saved successfully in:")
print(results_dir)