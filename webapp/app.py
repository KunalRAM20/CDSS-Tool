"""
Flask web application — SeizeIT2 Clinical Decision-Support UI.

Workflow:
    Select / Upload SeizeIT2 patient  ->  AI prediction (calibrated probability + 5-level tier + XAI)
                                      ->  Multimodal corroboration (ECG, EMG, Movement, Semiology)
                                      ->  Physician-reviewable clinical report
                                      ->  Doctor validation & sign-off
                                      ->  Approved JSON / PDF export

Run:  python webapp/app.py   then open http://127.0.0.1:5000
"""
from __future__ import annotations

import io
import json
import os
import re
import secrets
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from flask import (Flask, abort, flash, jsonify, redirect, render_template,
                   request, send_file, session, url_for)
from werkzeug.utils import secure_filename

# Allow "python webapp/app.py" from anywhere
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data.dataset_registry import (dataset_catalog, seizeit2_runs,
                                   seizeit2_subjects, selected_seizeit2_subject,
                                   subject_events)
from data.load_dataset import load_eeg_segments
from src.models.composite_severity import compute_multimodal_severity
from src.models.severity import compute_severity
from src.processing.eeg_recording import (aggregate_candidate_events,
                                          assess_window_quality,
                                          load_recording, recording_hash)
from src.processing.multimodal_processor import load_and_process_multimodal_recording
from src.reporting.report_generator import generate_report
from src.reporting.structured_report import (as_json_bytes, as_pdf_bytes,
                                              build_report_schema)
from webapp import db
from webapp.file_security import validate_upload


class _LazyPredictor:
    """Defer the ML runtime import stack until the model is first used."""

    def __init__(self):
        self._delegate = None

    def _resolve(self):
        if self._delegate is None:
            from src.models.inference import PREDICTOR as predictor
            self._delegate = predictor
        return self._delegate

    def load(self):
        return self._resolve().load()

    @property
    def metadata(self):
        return self._resolve().metadata

    def predict_segment(self, segment):
        return self._resolve().predict_segment(segment)


PREDICTOR = _LazyPredictor()


def explain(feature_vector):
    """Load the explainability stack only for an actual prediction."""
    from src.explainability.xai import explain as explain_prediction
    return explain_prediction(feature_vector)


app = Flask(__name__)
if config.ENVIRONMENT == "production" and not os.environ.get("FLASK_SECRET_KEY"):
    raise RuntimeError("FLASK_SECRET_KEY is required when CDSS_ENV=production.")
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=config.ENVIRONMENT == "production",
)
db.init_db()


@app.after_request
def _security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' data: https:; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; script-src 'self' 'unsafe-inline' https://cdnjs.cloudflare.com https://cdn.jsdelivr.net; font-src 'self' https://fonts.gstatic.com data:; "
        "form-action 'self'; frame-ancestors 'none'")
    if config.ENVIRONMENT == "production":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


@app.before_request
def _protect_post_requests():
    """Reject cross-site form posts."""
    if request.method != "POST":
        return None
    expected = session.get("_csrf_token", "")
    supplied = request.form.get("_csrf_token", "")
    if not expected or not secrets.compare_digest(expected, supplied):
        abort(400, description="Invalid or missing form security token.")
    return None


@app.context_processor
def _form_security_token():
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_urlsafe(32)
    return {"csrf_token": session["_csrf_token"]}


# --------------------------------------------------------------------------- #
# Helpers & Model Status
# --------------------------------------------------------------------------- #
def _model_meta():
    """Read lightweight status metadata without importing the ML runtime."""
    if not (os.path.exists(config.BEST_MODEL_PATH) and
            os.path.exists(config.METRICS_PATH)):
        return None
    try:
        with open(config.METRICS_PATH, encoding="utf-8") as fh:
            metadata = json.load(fh)
        if not isinstance(metadata, dict):
            raise ValueError("Model metadata must be a JSON object")
        return metadata
    except Exception as exc:
        app.logger.warning("Model unavailable: %s", exc)
        return None


def _expected_model_length() -> int:
    meta = _model_meta()
    if meta and meta.get("segment_length"):
        return int(meta["segment_length"])
    return int(config.SEGMENT_LENGTH)


def _window_segments(segment: np.ndarray, expected: int, sampling_rate: float,
                     overlap: float = config.WINDOW_OVERLAP):
    """Yield fixed-length windows with exact timestamps."""
    step = max(1, int(round(expected * (1.0 - overlap))))
    if segment.size <= expected:
        yield {
            "start_index": 0,
            "end_index": int(segment.size),
            "start_seconds": 0.0,
            "end_seconds": float(segment.size / sampling_rate),
            "signal": segment if segment.size == expected else np.pad(segment, (0, expected - segment.size)),
        }
        return

    for start in range(0, segment.size - expected + 1, step):
        end = start + expected
        yield {
            "start_index": int(start),
            "end_index": int(end),
            "start_seconds": float(start / sampling_rate),
            "end_seconds": float(end / sampling_rate),
            "signal": segment[start:end],
        }


def _infer_gender_from_name(name: str) -> str | None:
    """Infer biological sex from given name as an intelligent default if not explicitly selected."""
    if not name:
        return None
    cleaned = re.sub(r"[^a-zA-Z\s]", "", str(name)).strip().lower()
    first_name = cleaned.split()[0] if cleaned else ""
    if not first_name:
        return None

    female_names = {
        "komal", "priya", "pooja", "puja", "neha", "anjali", "sneha", "ritu",
        "sunita", "anita", "sita", "geeta", "gita", "rekha", "kavita", "shweta",
        "deepika", "divya", "meena", "mina", "radha", "aarti", "arti", "simran",
        "tanvi", "rashmi", "swati", "jyoti", "monika", "sonia", "sonal", "payal",
        "preeti", "priti", "sakshi", "muskan", "nisha", "dimple", "shreya", "khushi",
        "pallavi", "sapna", "sapana", "riya", "diya", "tanu", "tanya", "vandana",
        "mary", "sarah", "emma", "lisa", "anna", "emily", "maria", "jessica", "ashley",
        "jennifer", "amanda", "elizabeth", "stephanie", "rebecca", "laura", "michelle"
    }
    male_names = {
        "karan", "rahul", "amit", "rohit", "rohan", "vikas", "vikram", "raj", "rajesh",
        "suresh", "ajay", "vijay", "deepak", "manoj", "sanjay", "anil", "sunil",
        "ashok", "alok", "pankaj", "rakesh", "vinod", "mukesh", "dinesh", "mahesh",
        "abhishek", "gaurav", "mohit", "ankit", "ayush", "varun", "kunal", "prateek",
        "harsh", "aman", "arun", "nitin", "sachin", "sourabh", "saurabh", "rishabh",
        "john", "david", "michael", "james", "robert", "william", "joseph", "charles",
        "thomas", "daniel", "matthew", "anthony", "donald", "mark", "paul", "steven"
    }

    if first_name in female_names:
        return "Female"
    if first_name in male_names:
        return "Male"
    if first_name.endswith(("a", "i", "ee", "ya", "ti", "ni", "ri", "li", "mi", "shi", "ka")) and first_name not in {
        "krishna", "rama", "shiva", "brahma", "indra", "surya", "rana", "aditya", "arya", "shaurya"
    }:
        return "Female"
    return None


def _analyze_recording(segment: np.ndarray, modality: dict) -> dict[str, Any]:
    """Analyze single/multi-channel EEG in fixed 2-second windows using genuine model."""
    segment = np.asarray(segment, dtype=np.float64).squeeze()
    if segment.ndim > 1:
        segment = segment[0]
    expected = _expected_model_length()
    metadata = modality.get("recording_metadata") or {}
    sampling_rate = float(metadata.get("sampling_rate") or config.SAMPLING_RATE)

    channels_used = list(metadata.get("channel_names") or ["Wearable EEG 1"])
    if channels_used:
        channels_used = [str(channels_used[0])]

    windows = []
    valid_predictions = []

    for idx, win in enumerate(_window_segments(segment, expected, sampling_rate), start=1):
        quality = assess_window_quality(win["signal"], sampling_rate)
        entry = {
            "window_index": idx,
            "start_index": win["start_index"],
            "end_index": win["end_index"],
            "start_seconds": round(win["start_seconds"], 2),
            "end_seconds": round(win["end_seconds"], 2),
            "channels_used": channels_used,
            "quality_status": quality["status"],
            "quality_issues": quality["issues"],
            "warnings": quality.get("warnings", []),
            "decision_threshold": None,
            "seizure_probability": None,
            "predicted_class": "abstain",
            "model_evidence_level": None,
            "abstention_reason": None,
            "model_name": None,
        }

        if quality["status"] == "unsuitable":
            entry["abstention_reason"] = "Window unsuitable for reliable prediction (artifact/flat)."
            windows.append(entry)
            continue

        prediction = PREDICTOR.predict_segment(win["signal"])
        entry.update({
            "decision_threshold": prediction["decision_threshold"],
            "seizure_probability": prediction["seizure_probability"],
            "predicted_class": prediction["prediction_label"],
            "model_evidence_level": prediction["severity"]["level"],
            "uncertainty": float(1.0 - abs(prediction["seizure_probability"] - 0.5) * 2.0),
            "model_name": prediction.get("model_name"),
            "feature_vector": prediction["feature_vector"],
            "features": prediction["features"],
            "severity": prediction["severity"],
        })
        valid_predictions.append(entry)
        windows.append(entry)

    if not valid_predictions:
        raise ValueError("The uploaded EEG windows are unsuitable for reliable prediction.")

    threshold = float(valid_predictions[0]["decision_threshold"] or 0.1927)
    candidate_events = aggregate_candidate_events(windows, threshold=threshold)

    # Deterministic classification: count windows crossing calibrated decision threshold
    positive_windows = [
        w for w in valid_predictions
        if float(w.get("seizure_probability") or 0.0) >= threshold or w.get("predicted_class") == "Seizure"
    ]

    # Clinically meaningful sustained seizure criteria:
    # A genuine seizure event lasts multiple seconds (at least 2 consecutive windows in candidate event, or >= 20% positive windows, or peak prob >= 0.50)
    sustained_events = [
        e for e in candidate_events
        if e.get("supporting_windows", 0) >= 2 or float(e.get("max_probability", 0.0)) >= 0.50
    ]
    is_seizure = bool(sustained_events or (len(positive_windows) >= max(2, int(round(len(valid_predictions) * 0.20)))))

    if is_seizure and positive_windows:
        # Seizure detected: pick the peak ictal window for XAI explanation & evidence tier
        representative = max(positive_windows, key=lambda w: float(w["seizure_probability"] or 0.0))
        seizure_call = 1
        prediction_label = "Seizure"
    else:
        # Clean background: pick the median background window so evidence tier is appropriately Level 1 / Level 2
        sorted_bg = sorted(valid_predictions, key=lambda w: float(w["seizure_probability"] or 0.0))
        representative = sorted_bg[len(sorted_bg) // 2]
        seizure_call = 0
        prediction_label = "No seizure"

    return {
        "seizure_probability": float(representative["seizure_probability"]),
        "seizure_prediction": seizure_call,
        "prediction_label": prediction_label,
        "decision_threshold": threshold,
        "operating_point": representative.get("operating_point", "balanced"),
        "severity": representative["severity"],
        "features": representative["features"],
        "feature_vector": representative["feature_vector"],
        "model_name": representative["model_name"],
        "data_source": "SeizeIT2 (OpenNeuro ds005873)",
        "window_analysis": [{
            k: v for k, v in w.items() if k not in {"feature_vector", "features", "severity"}
        } for w in windows],
        "candidate_events": candidate_events,
        "positive_windows_count": len(positive_windows),
        "total_windows_count": len(valid_predictions),
    }


def _decode_patient_data(patient):
    """Load stored patient context and EEG segment."""
    try:
        modality = json.loads(patient["modality_json"])
        segment = np.asarray(json.loads(patient["segment_json"]), dtype=np.float64)
    except Exception:
        return None, None
    if not isinstance(modality, dict) or segment.ndim != 1 or not np.all(np.isfinite(segment)):
        return None, None
    return modality, segment


def _create_report_for_patient(patient):
    """Analyze one verified patient record and persist its report atomically."""
    modality, segment = _decode_patient_data(patient)
    if modality is None or segment is None:
        return None, "Patient data is malformed. No report could be made."
    if _model_meta() is None:
        return None, "No trained SeizeIT2 model found. Run: python scripts/train.py"

    try:
        result = _analyze_recording(segment, modality)
        xai = explain(result["feature_vector"])
        xai["window_analysis"] = result.get("window_analysis", [])
        xai["candidate_events"] = result.get("candidate_events", [])

        # Real multimodal corroboration
        vitals = modality.get("vitals") or {}
        emg_data = modality.get("emg") or {}
        mov_data = modality.get("movement") or {}
        profile = modality.get("subject_profile") or {}
        semiology = modality.get("semiology") or {}

        multimodal_sev = compute_multimodal_severity(
            eeg_level=result["severity"]["level"],
            vitals=vitals,
            emg=emg_data,
            movement=mov_data,
            profile=profile,
            semiology=semiology,
            is_seizure=bool(result["seizure_prediction"] == 1)
        )
        result["composite_severity"] = multimodal_sev
        xai["composite_severity"] = multimodal_sev

        report_patient = dict(modality)
        report_patient["patient_id"] = patient["id"]
        report_patient["name"] = patient["name"]
        if "age" in patient.keys() and patient["age"]:
            report_patient["age"] = patient["age"]
        if "sex" in patient.keys() and patient["sex"]:
            report_patient["sex"] = patient["sex"]

        report_text = generate_report(report_patient, result, xai)
        result_for_db = {k: v for k, v in result.items() if k != "feature_vector"}
        result_for_db["xai"] = xai

        _, report_id = db.create_prediction_and_report(patient["id"], result_for_db, report_text)
        return report_id, None
    except Exception as exc:
        app.logger.exception("Patient analysis failed for id=%s", patient["id"])
        return None, f"Patient analysis error: {exc}"


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    return render_template("index.html", stats=db.dashboard_stats(),
                           meta=_model_meta(), reports=db.list_reports()[:8])


@app.route("/health/live")
def health_live():
    return {"status": "ok"}


@app.route("/health/ready")
def health_ready():
    return {"status": "ready", "model_available": _model_meta() is not None}


@app.route("/patients")
def patients():
    rows = []
    for patient in db.list_patients():
        item = dict(patient)
        vals = db.get_patient_validations(patient["id"])
        item["validations_history"] = [dict(v) for v in vals]
        if vals:
            latest = vals[0]
            item["latest_doctor_name"] = latest["doctor_name"]
            item["latest_decision"] = latest["decision"]
            item["latest_validated_at"] = latest["validated_at"]
        rows.append(item)
    return render_template("patients.html", patients=rows)


@app.route("/patients/<int:patient_id>/delete", methods=["GET", "POST"])
def delete_patient(patient_id):
    summary = db.patient_delete_summary(patient_id)
    if summary is None:
        abort(404)

    if request.method == "POST":
        if request.form.get("confirmation", "").strip() != str(patient_id):
            flash(f"Deletion cancelled: type patient ID {patient_id} exactly.", "error")
            return redirect(url_for("delete_patient", patient_id=patient_id))
        deleted = db.delete_patient(patient_id)
        if deleted is None:
            abort(404)
        failures = []
        for path in deleted.get("stored_paths", []):
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception as exc:
                    failures.append((path, str(exc)))
        if failures:
            db.record_file_deletion_failures(patient_id, failures)
        successes = [p for p in deleted.get("stored_paths", []) if p not in {f[0] for f in failures}]
        if successes:
            db.complete_file_deletions(patient_id, successes)
        flash(f"Deleted patient #{patient_id} and associated clinical records.", "ok")
        return redirect(url_for("patients"))

    return render_template("delete_patient.html", summary=summary)


@app.route("/datasets")
def datasets():
    return render_template("datasets.html", datasets=dataset_catalog(),
                           seizeit2=seizeit2_subjects())


@app.route("/datasets/seizeit2/<subject_id>")
def seizeit2_subject(subject_id):
    try:
        subject = selected_seizeit2_subject(subject_id)
        runs = seizeit2_runs(subject_id)
    except KeyError:
        abort(404)
    return render_template("seizeit2_subject.html", subject=subject, runs=runs)


@app.route("/upload", methods=["GET", "POST"])
def upload():
    """Register and analyze a SeizeIT2 participant or custom EEG upload."""
    if request.method == "POST":
        patient_name = request.form.get("patient_name", "").strip()
        if patient_name:
            candidates = db.find_patients_by_exact_name(patient_name)
            if not candidates:
                flash(f"No data is provided with this name. Please register patient '{patient_name}'.", "error")
                return render_template("new_case.html", patients=db.list_patients(),
                                       seizeit2=seizeit2_subjects(), matches=[], searched_name=patient_name), 200
            if len(candidates) > 1:
                flash("More than one registered patient matches this name. Please select by patient ID.", "error")
                return render_template("new_case.html", patients=db.list_patients(),
                                       seizeit2=seizeit2_subjects(), matches=candidates, searched_name=patient_name), 200
            patient = candidates[0]
            modality, segment = _decode_patient_data(patient)
            if modality and modality.get("legacy"):
                flash("This legacy demo record cannot be reanalyzed.", "error")
                return render_template("new_case.html", patients=db.list_patients(),
                                       seizeit2=seizeit2_subjects(), matches=[], searched_name=""), 200
            report_id, error = _create_report_for_patient(patient)
            if error:
                flash(error, "error")
                return redirect(url_for("upload"))
            return redirect(url_for("report", report_id=report_id))

        return register_patient()

    registry = []
    for patient in db.list_patients():
        modality, segment = _decode_patient_data(patient)
        if modality is None or segment is None:
            continue
        registry.append({
            "id": patient["id"],
            "name": patient["name"],
            "eeg_source": patient["eeg_source"],
            "prediction_supported": True,
        })

    return render_template("new_case.html", patients=registry,
                           seizeit2=seizeit2_subjects(),
                           matches=[], searched_name="")


@app.route("/patients/register", methods=["GET", "POST"])
def register_patient():
    """Register source-backed SeizeIT2 participant data or upload custom EEG."""
    if request.method == "POST":
        # Reject non-finite numbers if provided
        for field in ("age", "heart_rate_bpm", "eeg_sampling_rate"):
            raw_val = request.form.get(field)
            if raw_val is not None and raw_val.strip():
                try:
                    parsed_num = float(raw_val)
                    if not np.isfinite(parsed_num):
                        flash(f"Field '{field}' must be a finite number.", "error")
                        return render_template("upload.html", meta=_model_meta(),
                                               seizeit2=seizeit2_subjects()), 200
                except ValueError:
                    flash(f"Field '{field}' must be a finite number.", "error")
                    return render_template("upload.html", meta=_model_meta(),
                                           seizeit2=seizeit2_subjects()), 200

        case_source = request.form.get("case_source", "manual")
        name = request.form.get("name", "").strip()
        sex = request.form.get("sex", "").strip() or None
        age = request.form.get("age", "").strip()
        age_val = int(age) if age and age.isdigit() else None
        clinical_notes = request.form.get("clinical_notes", "").strip() or None

        if case_source == "manual" and (not sex or sex.lower() in ("unspecified", "none", "auto")):
            inferred = _infer_gender_from_name(name)
            sex = inferred if inferred else None

        modality = {
            "age": age_val,
            "sex": sex,
            "clinical_notes": clinical_notes,
            "source_dataset": "SeizeIT2 (OpenNeuro ds005873)",
            "prediction_supported": True,
        }
        segment = np.array([], dtype=np.float64)
        src = "SeizeIT2"
        eeg_group = "focal epilepsy monitoring"

        if case_source == "seizeit2":
            subject_id = request.form.get("seizeit2_subject", "").strip()
            if not subject_id:
                flash("Select a SeizeIT2 participant.", "error")
                return redirect(url_for("upload"))

            try:
                subject = selected_seizeit2_subject(subject_id)
            except KeyError:
                flash("Subject not found in SeizeIT2 dataset.", "error")
                return redirect(url_for("upload"))

            runs = subject.get("runs", [])
            if not runs:
                flash(f"No runs found for participant {subject_id}.", "error")
                return redirect(url_for("upload"))

            run_idx = int(request.form.get("seizeit2_run", 1) or 1)
            selected_run = next((r for r in runs if r["run"] == run_idx), runs[0])

            # Read genuine EEG EDF
            eeg_path = selected_run["modalities"].get("eeg", {}).get("path")
            if not eeg_path or not os.path.isfile(eeg_path):
                # Download run on the fly if needed
                from data.download_data import download_subject_run
                downloaded = download_subject_run(subject_id, run_idx)
                if "eeg" in downloaded:
                    eeg_path = str(downloaded["eeg"])
                else:
                    flash("Could not fetch EEG recording for this run.", "error")
                    return redirect(url_for("upload"))

            recording, eeg_metadata = _parse_uploaded_eeg(eeg_path, f"{subject_id}_run-{run_idx:02d}_eeg.edf", config.SAMPLING_RATE)
            segment = recording.signal[:, 0] if recording.signal.ndim == 2 else recording.signal.reshape(-1)

            # Cap long recordings for web performance (first 60s or around first seizure)
            events = selected_run.get("events", [])
            seizures = [e for e in events if str(e.get("eventType", "")).startswith("sz")]
            semiology = {}
            if seizures:
                first_sz = seizures[0]
                onset_sec = float(first_sz.get("onset", 0.0))
                dur_sec = float(first_sz.get("duration", config.WINDOW_SECONDS))
                # Crop around seizure onset
                start_samp = max(0, int(round(max(0.0, onset_sec - 5.0) * config.SAMPLING_RATE)))
                end_samp = min(len(segment), start_samp + int(round(config.ANALYSIS_SECONDS_LIMIT * config.SAMPLING_RATE)))
                segment = segment[start_samp:end_samp]
                semiology = {
                    "event_type": first_sz.get("eventType", "sz_foc"),
                    "lateralization": first_sz.get("lateralization", "n/a"),
                    "localization": first_sz.get("localization", "n/a"),
                    "vigilance": first_sz.get("vigilance", "n/a"),
                    "impaired_awareness": "_ia_" in first_sz.get("eventType", ""),
                    "motor": "_m_" in first_sz.get("eventType", ""),
                }
            else:
                segment = segment[:int(round(config.ANALYSIS_SECONDS_LIMIT * config.SAMPLING_RATE))]
                semiology = {"event_type": "bckg", "impaired_awareness": False, "motor": False}

            # Process participant's multimodal sensors (ECG, EMG, MOV)
            multi = load_and_process_multimodal_recording(subject_id, run_idx)
            modality.update({
                "subject_id": subject_id,
                "run": run_idx,
                "sex": sex or subject.get("sex"),
                "recording_metadata": eeg_metadata,
                "vitals": multi.get("vitals", {}),
                "emg": multi.get("emg", {}),
                "movement": multi.get("movement", {}),
                "subject_profile": {
                    "seizure_count": subject.get("seizure_count", len(seizures)),
                    "monitored_hours": subject.get("monitored_hours", 1.0),
                    "seizures_per_24h": round(float(subject.get("seizure_count", len(seizures))) / max(0.1, float(subject.get("monitored_hours", 1.0))) * 24.0, 2),
                },
                "semiology": semiology,
            })
            if not name:
                name = f"{subject_id}_run-{run_idx:02d}"

        elif case_source == "manual":
            src, eeg_group = "manual upload", "uploaded recording"
            storage = request.files.get("eeg_file")
            sampling_rate = float(request.form.get("eeg_sampling_rate") or config.SAMPLING_RATE)
            channel_names = request.form.get("eeg_channel_names", "").strip() or None

            if storage is None or not storage.filename:
                flash("Upload an EEG file to continue.", "error")
                return redirect(url_for("upload"))

            if not name:
                name = secure_filename(os.path.splitext(storage.filename)[0]) or "uploaded-eeg"

            validation = validate_upload(storage, "eeg_file", config.MAX_UPLOAD_BYTES)
            filename = secure_filename(validation["original_name"]) or "eeg-recording.bin"
            stored_name = f"eeg_{uuid.uuid4().hex}_{filename}"
            case_dir = os.path.join(config.UPLOADS_DIR, "recordings")
            os.makedirs(case_dir, exist_ok=True)
            path = os.path.join(case_dir, stored_name)
            storage.save(path)

            recording, eeg_metadata = _parse_uploaded_eeg(path, validation["original_name"], sampling_rate, channel_names=channel_names)
            segment = recording.signal[:, 0] if recording.signal.ndim == 2 else recording.signal.reshape(-1)
            # Limit length for web responsiveness
            max_samps = int(round(config.ANALYSIS_SECONDS_LIMIT * sampling_rate))
            segment = segment[:max_samps]
            modality["recording_metadata"] = eeg_metadata

        pid, _ = db.get_or_create_patient(
            name=name, age=modality.get("age"), sex=modality.get("sex"),
            eeg_source=src, eeg_group=eeg_group,
            segment=segment, modality=modality)

        patient = db.get_patient(pid)
        report_id, error = _create_report_for_patient(patient)
        if error:
            flash(f"Patient '{name}' registered. {error}", "warning")
            return redirect(url_for("predict", patient_id=pid))

        flash(f"EEG analysis complete for patient '{name}'.", "ok")
        return redirect(url_for("report", report_id=report_id))

    return render_template("upload.html", meta=_model_meta(),
                           seizeit2=seizeit2_subjects())


def _parse_uploaded_eeg(path: str, original_name: str, sampling_rate: float | None, channel_names: str | None = None):
    recording = load_recording(path, sampling_rate=sampling_rate, channel_names=channel_names)
    metadata = dict(recording.metadata)
    metadata.update({
        "original_filename": original_name,
        "sha256": recording_hash(path),
        "size_bytes": os.path.getsize(path),
        "sampling_rate": recording.sampling_rate,
        "duration_seconds": recording.duration_seconds,
        "sample_count": recording.sample_count,
        "channel_count": recording.channel_count,
        "channel_names": recording.channel_names,
    })
    return recording, metadata


@app.route("/predict/<int:patient_id>", methods=["GET", "POST"])
def predict(patient_id):
    patient = db.get_patient(patient_id)
    if patient is None:
        abort(404)

    if request.method == "POST":
        report_id, error = _create_report_for_patient(patient)
        if error:
            flash(error, "error")
            return redirect(url_for("predict", patient_id=patient_id))
        return redirect(url_for("report", report_id=report_id))

    modality, segment = _decode_patient_data(patient)
    modality = modality or {}
    modality["prediction_supported"] = _model_meta() is not None and segment is not None and len(segment) > 0

    return render_template("predict.html", patient=patient, modality=modality,
                           files=db.list_case_files(patient_id))


@app.route("/report/<int:report_id>")
def report(report_id):
    bundle = db.get_report_bundle(report_id)
    if bundle is None:
        abort(404)

    try:
        modality = json.loads(bundle["modality_json"]) if bundle["modality_json"] else {}
    except Exception:
        modality = {}
    try:
        xai = json.loads(bundle["xai_json"]) if bundle["xai_json"] else {}
    except Exception:
        xai = {}

    val_id = request.args.get("validation_id", type=int)
    validation = db.get_validation_by_id(val_id) if val_id else db.get_validation(report_id)
    display_severity = {
        "level": bundle["severity_level"],
        "label": bundle["severity_label"],
        "score": bundle["severity_score"] if bundle["severity_score"] is not None else bundle["seizure_prob"],
    }
    validations_history = db.get_report_validations(report_id)
    meta = _model_meta() or {}
    decision_threshold = float(meta.get("decision_threshold", config.DEFAULT_THRESHOLD))

    return render_template("report.html", b=bundle, modality=modality, xai=xai,
                           validation=validation, validations_history=validations_history,
                           display_severity=display_severity,
                           severity_levels=config.SEVERITY_LEVELS,
                           composite_severity=xai.get("composite_severity"),
                           decision_threshold=decision_threshold,
                           meta=meta)


@app.route("/validate/<int:report_id>", methods=["GET", "POST"])
def validate(report_id):
    bundle = db.get_report_bundle(report_id)
    if bundle is None:
        abort(404)

    if request.method == "POST":
        doctor_name = request.form.get("doctor_name", "").strip()
        decision = request.form.get("decision", "")
        if not doctor_name:
            flash("Reviewing physician name is required.", "error")
            return redirect(url_for("validate", report_id=report_id))
        if decision not in {"approve", "modify", "reject"}:
            flash("Choose a valid review decision.", "error")
            return redirect(url_for("validate", report_id=report_id))

        db.create_validation(
            report_id=report_id,
            doctor_name=doctor_name,
            decision=decision,
            edited_content=request.form.get("content", ""),
            notes=request.form.get("notes", "").strip())
        flash(f"Report #{report_id} validated successfully with status '{decision}'.", "ok")
        return redirect(url_for("report", report_id=report_id))

    validation = db.get_validation(report_id)
    return render_template("validate.html", b=bundle, validation=validation)


@app.route("/report/<int:report_id>/export.json")
def export_report_json(report_id):
    bundle = db.get_report_bundle(report_id)
    if bundle is None:
        abort(404)
    validation = db.get_validation(report_id)
    if validation is None or validation["decision"] not in {"approve", "modify", "reject"}:
        flash("Physician validation required before exporting official report.", "warning")
        return redirect(url_for("validate", report_id=report_id))
    payload = as_json_bytes(build_report_schema(bundle, validation, []))
    return send_file(io.BytesIO(payload), mimetype="application/json",
                     as_attachment=True, download_name=f"seizeit2-report-{report_id}.json")


@app.route("/report/<int:report_id>/export.pdf")
def export_report_pdf(report_id):
    bundle = db.get_report_bundle(report_id)
    if bundle is None:
        abort(404)
    validation = db.get_validation(report_id)
    if validation is None or validation["decision"] not in {"approve", "modify", "reject"}:
        flash("Physician validation required before exporting official PDF report.", "warning")
        return redirect(url_for("validate", report_id=report_id))
    payload = as_pdf_bytes(build_report_schema(bundle, validation, []))
    return send_file(io.BytesIO(payload), mimetype="application/pdf",
                     as_attachment=True, download_name=f"seizeit2-report-{report_id}.pdf")


FEATURE_HUMAN_NAMES = {
    "spectral_centroid": "Spectral Centroid",
    "beta_rel_power": "Beta Band Relative Power",
    "spectral_entropy": "Spectral Entropy",
    "delta_abs_power": "Delta Absolute Power",
    "gamma_abs_power": "Gamma Absolute Power",
    "line_length": "Waveform Line Length",
    "std": "Signal Variability (Std)",
    "rms": "Root-Mean-Square Amplitude",
    "mean_abs": "Mean Absolute Amplitude",
    "zero_cross_rate": "Zero-Crossing Rate",
    "hjorth_activity": "Hjorth Activity",
    "hjorth_mobility": "Hjorth Mobility",
    "hjorth_complexity": "Hjorth Complexity",
}


@app.template_filter("human_feature_name")
def human_feature_name_filter(name):
    if not name:
        return ""
    return FEATURE_HUMAN_NAMES.get(str(name).strip(), str(name).replace("_", " ").title())


@app.template_filter("severity_class")
def severity_class(level):
    return {1: "sev-1", 2: "sev-2", 3: "sev-3", 4: "sev-4", 5: "sev-5"}.get(int(level), "sev-1")


@app.template_filter("review_state")
def review_state_filter(value):
    token = str(value or "").strip().lower()
    return {"approve": "approved", "modify": "modified", "reject": "rejected"}.get(token, token or "draft")


def main():
    db.init_db()
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    model_meta = _model_meta()
    if model_meta is None:
        print("\n[warn] No trained model found. Run: python -m src.models.train\n")

    # Suppress verbose default Flask / Werkzeug console noise
    import logging
    log = logging.getLogger("werkzeug")
    log.setLevel(logging.ERROR)

    from banner import start_continuous_banner

    host = "127.0.0.1"
    port = 5000
    loader = start_continuous_banner(host=host, port=port, model_ready=model_meta is not None)
    try:
        app.run(host=host, port=port, debug=False, use_reloader=False)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        loader.stop("Server stopped.")


if __name__ == "__main__":
    main()
