# SeizeIT2 Epilepsy Clinical Decision Support System (CDSS)

A clinical decision support tool that reads EEG recordings, flags likely seizure activity, and turns the model's output into a report a clinician can review, question and sign off.

The design goal is not "a classifier that predicts seizures". It is the whole path a hospital would actually need: load a recording, preprocess it, run a model, explain the prediction, corroborate it against other modalities, produce a structured report, and require a clinician to validate it before anything is exported.

> Research and coursework project. Not a medical device, not validated for clinical use, and not a substitute for clinical judgement.

---

## The problem

Epilepsy diagnosis and monitoring depend on someone reading hours of EEG and spotting short, easily missed events. Seizures occupy a tiny fraction of a recording, so the interesting signal is buried in a very long tail of normal activity. Two things follow:

- A model has to work with strong class imbalance, not on a balanced benchmark.
- A prediction on its own is not usable. A clinician needs to see *why* the model fired, how strong the evidence is, and whether the rest of the patient's data agrees.

This project treats the second point as the main problem.

## What it does

1. **Loads real EEG data** from the SeizeIT2 epilepsy dataset (OpenNeuro `ds005873`), or a custom file (`.edf`, `.csv`, `.txt`, `.npy`).
2. **Preprocesses and featurises** the signal: bandpass filtering, windowing, and band-power features across the standard EEG bands.
3. **Classifies** each window with a calibrated model, producing a seizure probability rather than a bare label.
4. **Maps probability to evidence**: five levels from *Very low* to *Very high*.
5. **Explains** the prediction with SHAP/LIME so the contributing features are visible.
6. **Corroborates** the EEG evidence against the patient's other modalities (heart rate, seizure burden, semiology) into a composite severity score.
7. **Generates a structured clinical report** and a PDF.
8. **Requires clinician sign-off** in the web app before the report can be exported as JSON or PDF.

## Pipeline

```
EEG recording (.edf/.csv/.txt/.npy or SeizeIT2 subject)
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

`setup.sh` checks for a suitable Python, creates `.venv`, installs the requirements, and starts the web app at <http://127.0.0.1:5000>.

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

### Data

The SeizeIT2 dataset is not vendored into the repo. Fetch it with:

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

Trained artefacts and run metadata are written to `models_store/` (`best_model.joblib`, `metrics.json`, feature names, XAI background sample) and are not committed to the repo.

<!-- PLACEHOLDER: paste the numbers from models_store/metrics.json after a run -->

| Metric | Value |
| --- | --- |
| Sensitivity | _to add_ |
| Specificity | _to add_ |
| Precision | _to add_ |
| F1 | _to add_ |
| ROC-AUC | _to add_ |
| Subjects / windows evaluated | _to add_ |

<!-- END PLACEHOLDER -->

## Screenshots

<!-- PLACEHOLDER: replace each image path once the screenshots or recording are available -->

**1. Upload and select a patient**

![Patient selection](docs/screenshots/01-upload.png)

**2. Prediction with evidence tier and explanation**

![Prediction and XAI](docs/screenshots/02-prediction.png)

**3. Multimodal corroboration**

![Multimodal summary](docs/screenshots/03-multimodal.png)

**4. Clinician review, sign-off and export**

![Clinician sign-off](docs/screenshots/04-signoff.png)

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

## Author

**Kunal Mehta** — MSc Computer Science, University of Hertfordshire
[github.com/KunalRAM20](https://github.com/KunalRAM20) · [linkedin.com/in/kunal-mehta-319236250](https://www.linkedin.com/in/kunal-mehta-319236250)
