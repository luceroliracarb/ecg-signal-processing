# ECG Signal Processing and R-Peak Detection

An educational biomedical engineering portfolio project focused on digital electrocardiogram (ECG) signal processing, R-peak detection, heart rate estimation, and quantitative algorithm performance evaluation using Python.

## Objectives

* Load and visualize real ECG signals.
* Analyze ECG frequency components using the FFT.
* Apply digital filtering for signal preprocessing.
* Evaluate the effect of filtering on ECG signals.
* Detect R-peaks and calculate RR intervals.
* Estimate heart rate.
* Evaluate detection performance against reference annotations.
* Assess performance across multiple ECG recordings.

## Dataset

This project uses the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) (version 1.0.0), available through PhysioNet.

* Sampling frequency: 360 Hz.
* Selected lead: MLII.
* Development record: 100.
* Test records: 101, 105, 106, 109, 114, and 200.
* Seven complete recordings analyzed during multi-record evaluation.
* Data accessed directly through the WFDB library.

## Methodology

1. ECG acquisition and visualization.
2. Frequency-domain analysis using the FFT.
3. Butterworth bandpass filtering.
4. Power spectral density and QRS amplitude and timing evaluation.
5. R-peak detection using peak prominence.
6. RR interval and heart rate estimation.
7. One-to-one reference annotation matching.
8. Multi-record performance evaluation.

### Filter Parameters

|Parameter|Value|
|-|-|
|Filter|Butterworth bandpass|
|Design order parameter|4|
|Lower cutoff|0.5 Hz|
|Upper cutoff|40 Hz|
|Implementation|Second-order sections (SOS)|
|Filtering method|Forward-backward, zero phase|

### Detection Parameters

|Parameter|Value|
|-|-|
|Method|SciPy find\_peaks|
|Minimum peak distance|250 ms|
|Minimum prominence|0.5 mV|
|Matching tolerance|±100 ms|

The same detection parameters were maintained across the evaluated recordings. The MLII channel was selected automatically for each full recording. A one-to-one temporal matching procedure was used to count true positives, false positives, and false negatives.

## Results

### Signal Visualization and Frequency Analysis

!\[Original ECG](results/01\_original\_ecg.png)

Additional plots: [ECG zoom](results/02_ecg_zoom.png) and [frequency spectrum](results/03_frequency_spectrum.png).

### Signal Filtering

The initial analysis was performed using a 10-second segment of record 100.

!\[ECG Filtering](results/04\_ecg\_filtering.png)

|Metric|Result|
|-|-:|
|Attenuation around 60 Hz|32.77 dB|
|Attenuation around 120 Hz|109.18 dB|
|Mean absolute QRS amplitude change|5.87%|
|Mean absolute peak shift after filtering|1.01 ms|

The filter evaluation used 11 interior QRS complexes. Attenuation values represent power reduction within narrow frequency bands surrounding 60 Hz and 120 Hz. The amplitude and peak shift metrics compare the original and filtered ECG in local QRS windows.

See the [filter evaluation plot](results/05_filter_evaluation.png) and [QRS evaluation data](results/qrs_filter_evaluation.csv).

### R-Peak Detection and Heart Rate

!\[R-Peak Detection](results/06\_r\_peak\_detection.png)

|Metric|Result|
|-|-:|
|Detected R-peaks|13|
|Mean RR interval|0.806 s|
|Estimated heart rate|74.44 bpm|

Heart rate was estimated as 60 divided by the mean RR interval in seconds.

!\[RR and Heart Rate Analysis](results/07\_rr\_heart\_rate.png)

### Reference Annotation Comparison

!\[Reference Annotation Comparison](results/08\_r\_peak\_validation.png)

The initial ECG segment includes a reference annotation labeled A (premature atrial beat) at approximately 5.678 s. The algorithm detected this beat; its classification was obtained from the database and was not predicted by the algorithm.

See the [detection metrics](results/detection_metrics.csv) and [matched peaks](results/r_peak_comparison.csv).

### Multi-Record Performance Evaluation

The aggregate test-set results exclude record 100, which was used during algorithm development. The reported sensitivity, positive predictive value (PPV), and F1-score are calculated from pooled detection counts across the six test recordings.

|Metric|Result|
|-|-:|
|Test recordings|6|
|Reference beats|13,476|
|True positives|13,058|
|False positives|2,230|
|False negatives|418|
|Sensitivity|96.90%|
|Positive predictive value|85.41%|
|F1-score|90.79%|
|Mean absolute timing error|3.50 ms|

!\[Multi-Record Performance](results/09\_multi\_record\_performance.png)

!\[Timing Error](results/10\_timing\_error.png)

Detailed results: [per-record metrics](results/multi_record_metrics.csv) and [test-set summary](results/test_set_summary.csv).

### Discussion

The detector achieved high sensitivity on the selected test recordings, but false positives reduced its PPV. Performance varied across recordings, with records 106 and 200 highlighting limitations of fixed detection thresholds and differences in ECG morphology. These results motivate further investigation into adaptive QRS detection.

## Limitations

* The detector uses fixed prominence and distance thresholds and primarily detects positive peaks.
* Noise and changes in QRS morphology may affect detection.
* The filter operates offline using forward-backward filtering.
* Timing error is calculated only for successfully matched peaks.
* Only a selected subset of the MIT-BIH database was evaluated.
* The 100 ms matching tolerance is a project evaluation choice.
* The algorithm detects beats but does not classify arrhythmias.
* The results do not constitute clinical validation.

## Future Improvements

* Adaptive QRS detection thresholds.
* Pan-Tompkins algorithm implementation and comparison.
* Evaluation across additional ECG recordings and databases.
* Real-time ECG processing.
* Heart rate variability analysis.

## Tools and Technologies

* Python 3.11
* NumPy
* SciPy
* Matplotlib
* Pandas
* WFDB
* Spyder
* Anaconda
* Git and GitHub

## Installation

Clone the repository:

```bash
git clone https://github.com/luceroliracarb/ecg-signal-processing.git
cd ecg-signal-processing
```

Install the required dependencies in a Python 3.11 environment:

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the scripts sequentially from the repository root, or open and run each script in Spyder:

```bash
python src/01\_ecg\_visualization.py
python src/02\_ecg\_frequency\_analysis.py
python src/03\_ecg\_filtering.py
python src/04\_filter\_evaluation.py
python src/05\_r\_peak\_detection.py
python src/06\_r\_peak\_validation.py
python src/07\_multi\_record\_evaluation.py
```

An internet connection is required to access the PhysioNet dataset. The scripts save figures and CSV results in the `results/` directory.

## References

1. Moody, G., \& Mark, R. (2005). MIT-BIH Arrhythmia Database (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2F305
2. Moody, G. B., \& Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine, 20(3), 45–50. https://doi.org/10.1109/51.932724
3. SciPy Signal Processing Documentation. https://docs.scipy.org/doc/scipy/reference/signal.html
4. WFDB Python Documentation. https://wfdb.readthedocs.io/

## Data Attribution

ECG data and reference annotations are sourced from the MIT-BIH Arrhythmia Database by George Moody and Roger Mark, distributed through PhysioNet under the Open Data Commons Attribution License v1.0. The figures and CSV results in this repository are derived from these data.

## Disclaimer

This project is intended for educational and research purposes only. It is not a clinically validated medical device or diagnostic tool.

## Author

Lucero Lira Carbonel  
Biomedical Engineering Student  
Universidad Peruana de Ciencias Aplicadas (UPC)  
Lima, Peru

December 2026

