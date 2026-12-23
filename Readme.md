# Epilepsy Seizure Detection and Clinical Decision Support System (CDSS)

A clinical decision support tool that reads EEG recordings, flags likely seizure activity, and turns the model's output into a report a clinician can review, question and sign off.

The evaluated task is binary ictal-versus-non-ictal detection on the Bonn/UCI EEG benchmark. SeizeIT2 physiological recordings and an open structural MRI dataset appear in the prototype as contextual sources only; neither is used to train or evaluate the seizure detector.

The design goal is not "a classifier that predicts seizures". It is the whole path a hospital would actually need: load a recording, preprocess it, run a model, explain the prediction, corroborate it against other modalities, produce a structured report, and require a clinician to validate it before anything is exported.

> Research and coursework project. Not a medical device, not validated for clinical use, and not a substitute for clinical judgement.

---

## The problem

Epilepsy diagnosis and monitoring depend on someone reading hours of EEG and spotting short, easily missed events. Seizures occupy a tiny fraction of a recording, so the interesting signal is buried in a very long tail of normal activity. Two things follow:

- A model has to work with strong class imbalance, not on a balanced benchmark.
- A prediction on its own is not usable. A clinician needs to see *why* the model fired, how strong the evidence is, and whether the rest of the patient's data agrees.

This project treats the second point as the main problem.

## What it does

1. **Loads real EEG data**: SeizeIT2 EDF recordings, or a custom file (`.edf`, `.csv`, `.txt`, `.npy`). The reported experiment instead uses the Bonn/UCI derivative: 500 recordings reshaped into 11,500 rows of 178 samples.
2. **Preprocesses and featurises** the signal: bandpass filtering, windowing, and band-power features across the standard EEG bands.
3. **Classifies** each window with a calibrated model, producing a seizure probability rather than a bare label.
4. **Maps probability to evidence**: five levels from *Very low* to *Very high*.
5. **Explains** the prediction with SHAP/LIME so the contributing features are visible.
6. **Corroborates** the EEG evidence against the patient's other modalities (heart rate, seizure burden, semiology) into a composite severity score.
7. **Generates a structured clinical report** and a PDF.
8. **Requires clinician sign-off** in the web app before the report can be exported as JSON or PDF.

## Pipeline

```
EEG recording (SeizeIT2 subject, or .edf/.csv/.txt/.npy)
        │
        ▼
Preprocessing        src/preprocessing/signal_processing.py
  bandpass 0.5–45 Hz, 4th-order filter, windowing
        │
        ▼
Feature extraction   src/preprocessing/feature_extraction.py
  delta / theta / alpha / beta / gamma band power + time-domain features
  (features cached by src/preprocessing/features_cache.py)
        │
        ▼
Model                src/models/train.py, classical.py, deep_learning.py
  RandomForest, ExtraTrees, SVM, KNN, GradientBoosting, XGBoost
  plus a small PyTorch network over raw windows
        │
        ▼
Calibration          src/models/calibrated.py
  sigmoid calibration, balanced class weights, threshold tuned for sensitivity
        │
        ▼
Severity             src/models/severity.py, composite_severity.py
  5-level EEG evidence tier + weighted multimodal corroboration
        │
        ▼
Explainability       src/explainability/xai.py
  SHAP / LIME, top-k contributing features
        │
        ▼
Reporting            src/reporting/report_generator.py, structured_report.py
  structured report + PDF (ReportLab)
        │
        ▼
Web app              webapp/app.py
  upload → prediction → report → clinician validation → JSON/PDF export
```

### Signal and model settings

All hyperparameters and thresholds live in `config.py` so they can be tuned in one place.

| Setting | Value |
| --- | --- |
| Bandpass filter | 0.5–45 Hz, 4th order |
| Frequency bands | delta 0.5–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Hz |
| Deep-learning window | 512 samples |
| Evaluation split | 80/20, 5-fold CV, fixed random state |
| Class weighting | balanced |
| Calibration | sigmoid |
| Sensitivity target | 0.90 |
| Evidence thresholds | 0.20 / 0.40 / 0.60 / 0.80 → 5 levels |
| Multimodal weights | EEG evidence 2.0, ictal heart rate 1.0, seizure burden 1.0, impaired awareness 0.5, motor semiology 0.5 |
| XAI | SHAP/LIME, top 6 features |

These are the constants the repository's prototype runs on. The final experiment reported below used a 0.5–40 Hz band-pass and a sensitivity-first target of at least 95% recall on the Bonn/UCI derivative.

## Tech stack

- **Python** (3.10+)
- **Signal and data**: NumPy, SciPy, pandas, PyWavelets, MNE, edfio
- **Machine learning**: scikit-learn, XGBoost, PyTorch
- **Explainability**: SHAP, LIME
- **Web**: Flask, SQLite, Jinja templates
- **Reporting**: ReportLab
- **Testing**: pytest

## Running it

### One-command setup

```bash
git clone https://github.com/KunalRAM20/CDSS-Tool.git
cd CDSS-Tool
./setup.sh
```

`setup.sh` checks for a suitable Python, creates `.venv`, installs the requirements, and starts the web app at http://127.0.0.1:5000.

### Manual

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Commands

```bash
python run_pipeline.py                 # end-to-end demo on real SeizeIT2 cases
python run_pipeline.py --file path/to/recording.edf   # your own EEG file
python run_pipeline.py --subject sub-001              # one SeizeIT2 participant
python run_pipeline.py --web                          # launch the clinical dashboard
```

### Data sources and their roles

Three datasets appear in this project, and their roles are different.

- **Bonn University / UCI EEG derivative**: the primary dataset. 500 single-channel EEG recordings reshaped into 11,500 rows of 178 samples, used to train, calibrate and evaluate the seizure detector whose results are reported below.
- **SeizeIT2 (OpenNeuro `ds005873`)**: synchronized EEG, ECG, EMG and movement from a separate cohort. Physiological context for the prototype demonstration; not an input to the seizure detector.
- **OpenNeuro `ds004199`**: structural T1/FLAIR MRI with lesion metadata from a separate cohort. Imaging context for the prototype demonstration; not an input to the seizure detector.

The cohorts are unrelated and are never identity-joined; the prototype keeps them in separate namespaces.

SeizeIT2 is not vendored into the repo. Fetch it with:

```bash
python data/download_data.py
```

`CDSS_MAX_SUBJECTS` caps how many participants are processed (default 8; set it to `all` to run the full set). `CDSS_ENV=production` turns off the research sandbox paths.

### Tests

```bash
pytest
```

The suite covers the core pipeline, EEG recording round-trip (including EDF write/read), the safety workflow, validation requirements, and the web app.

## Results

The reported results come from the final experiment on the Bonn/UCI derivative: 500 recordings split by recording, so every window from one recording stays in a single partition (60% train, 20% calibration, 20% test). Model selection used 5-fold recording-stratified cross-validation inside the training partition, optimising PR-AUC. Probabilities were sigmoid-calibrated on the calibration partition, and the decision threshold was chosen there with a sensitivity-first target of at least 95% recall. The test partition was untouched until final reporting.

Every model used the same 44 handcrafted features, extracted after a 4th-order Butterworth band-pass at 0.5–40 Hz: 15 statistical and time-domain features, 13 frequency-domain features from a Welch PSD across the five standard bands, 12 wavelet features from a 5-level Daubechies-4 decomposition, and 2 nonlinear complexity measures (Higuchi and Katz fractal dimension).

### Held-out test performance

Recall equals sensitivity in every row, so it is not repeated as a separate column.

| Model | Sensitivity | Specificity | Precision | F1 | ROC-AUC | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| Dummy prior | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.5000 | 0.8000 |
| Logistic Regression | 0.9935 | 0.9658 | 0.8788 | 0.9327 | 0.9961 | 0.9713 |
| Decision Tree | 0.9957 | 0.9576 | 0.8545 | 0.9197 | 0.9923 | 0.9652 |
| KNN | 0.9891 | 0.9712 | 0.8957 | 0.9401 | 0.9940 | 0.9748 |
| SVM | 0.9935 | 0.9810 | 0.9289 | 0.9601 | 0.9945 | 0.9835 |
| Extra Trees | 0.9978 | 0.9750 | 0.9089 | 0.9513 | 0.9991 | 0.9796 |

### Held-out confusion-matrix counts

| Model | TN | FP | FN | TP |
| --- | --- | --- | --- | --- |
| Dummy prior | 1840 | 0 | 460 | 0 |
| Logistic Regression | 1777 | 63 | 3 | 457 |
| Decision Tree | 1762 | 78 | 2 | 458 |
| KNN | 1787 | 53 | 5 | 455 |
| SVM | 1805 | 35 | 3 | 457 |
| Extra Trees | 1794 | 46 | 1 | 459 |

Extra Trees had the best grouped-CV PR-AUC among the non-baseline candidates (0.9819 ± 0.0214) and was carried forward. Logistic Regression was close behind (0.9746 ± 0.0237), so these numbers do not support the claim that a more complex model is automatically better than a simple one. After sigmoid calibration the selected operating threshold was 0.1329; on the untouched test recordings that produced 1 false negative and 46 false positives, with sensitivity 0.9978, specificity 0.9750, precision 0.9089, F1 0.9513, ROC-AUC 0.9991 and PR-AUC 0.9961. SVM had the best F1 (0.9601) and specificity (0.9810). The dummy prior detected no ictal test rows, which is the point of reporting it.

SHAP (TreeExplainer) on a representative held-out ictal prediction (probability 0.9694) attributed most of the positive contribution to mean absolute amplitude, standard deviation, RMS, peak-to-peak amplitude, line length, Hjorth activity, variance and energy, with the number-of-peaks feature pushing the other way. LIME is implemented as an optional fallback but was not available in the verification environment, so no LIME results are claimed.

### What these numbers are not

- Benchmark results on the Bonn/UCI derivative, not prospective clinical performance. A high ROC-AUC reflects separation within this dataset; it does not establish generalisation to continuous clinical EEG, other sensor configurations or new patient populations.
- The 46 false positives are why the output is presented for clinician review rather than as a diagnosis.
- The five evidence levels map a calibrated probability to a tier, informed by ILAE seizure-duration criteria, an emergency triage scale and the NHS3 score. That mapping is proposed, not validated, and the five Bonn source groups are acquisition categories, not clinical severity levels.
- SHAP describes model behaviour for one example, not clinical causality, and no clinician evaluation was performed.

### Reproducing this

The numbers above come from the final experiment on the Bonn/UCI derivative, run with the project's submitted code. The pipeline bundled in this repository is the SeizeIT2 prototype: `data/load_dataset.py` builds windows from SeizeIT2 EDF recordings and `config.py` points at `data/seizeit2`, so running `run_pipeline.py` here reproduces the prototype workflow, the explanations and the review app rather than the benchmark tables above. Trained artefacts and run metadata from a local run are written to `models_store/` (`best_model.joblib`, `metrics.json`, feature names, XAI background sample) and are not committed.

## Project layout

```
CDSS-Tool/
├── config.py                 # all paths, signal constants, thresholds, hyperparameters
├── run_pipeline.py           # CLI entry point
├── setup.sh                  # one-command setup and launch
├── data/                     # dataset loading, registry, download script
├── scripts/                  # demo, training and dataset test runners
├── src/
│   ├── preprocessing/        # filtering, windowing, feature extraction, feature cache
│   ├── models/               # classical + deep models, calibration, severity, inference
│   ├── explainability/       # SHAP / LIME
│   └── reporting/            # structured report and PDF generation
├── webapp/                   # Flask app, SQLite store, uploads, file security
└── tests/                    # core, EEG recording, safety workflow, validation, web
```

## Notes and limitations

- Trained and evaluated on SeizeIT2. Performance on other montages, sampling rates or patient populations is unknown.
- The multimodal weights and evidence thresholds are hand-set in `config.py`, not learned.
- The web app stores uploads and reports locally in SQLite; it is a single-user research tool, not a multi-tenant clinical system.
- A clinician must review and sign off every report before export. That step is deliberate.
- The scope is seizure detection on a benchmark dataset. Future seizure forecasting, prognosis, treatment recommendation and validated clinical severity grading are explicitly outside it.

## Author

**Kunal Mehta** — MSc Computer Science, University of Hertfordshire
github.com/KunalRAM20 · linkedin.com/in/kunal-mehta-319236250

