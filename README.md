# ECG Signal Anomaly Detection

A Streamlit app that classifies heartbeats (Normal, PVC, APB, LBBB, RBBB, Paced) from ECG signals and produces hospital-style reports.

## Features
- Three input sources: MIT-BIH online dataset (48 records), offline CSV upload (any sampling rate, any unit), ECG strip image upload
- Live animated ECG monitor with beep and alarm per beat
- Standby mode (flat line, all zeros) until a Patient ID is selected
- Automatic, per-recording precautions and triage level
- Validation panel: compares the system output with an original reading (beat-label CSV and/or heart rate)
- Exports: beat-by-beat CSV, clinical summary CSV, printable report, plain-language patient copy

## How the classifier works
- 26 features per beat: timing (pre/post R-R, relative to recent average), QRS width, direction, relative amplitudes and a 16-sample waveform shape. Amplitudes are relative, so units and gain do not matter.
- Random Forest with class weighting. Trained on all 48 MIT-BIH records (first 15 minutes each, normal beats capped per record).
- Honest accuracy: a second model is trained on 24 patients and tested on 24 different patients (shown in the app and in the Model Evaluation tab).

## Run locally
```
pip install -r requirements.txt
streamlit run ecg_app_hospital.py
```
The first run downloads the records from PhysioNet and trains the model (several minutes), then saves `ecg_model_v2.joblib`. Later runs load it instantly. Commit that file only if it is under 100 MB (GitHub limit).

## Reference file format (for the validation panel)
CSV with a `Time_s` (or `Sample`) column and a `Label` column using N, V, A, L, R or `/` (paced).

## Disclaimer
Educational screening aid only. It is not a medical diagnosis and does not replace a 12-lead ECG or evaluation by a qualified doctor.