"""
SeizeIT2 Dataset Registry and Multimodal Inspection Layer.

Provides complete introspection into the real OpenNeuro ds005873 dataset:
  - Participants catalog (from participants.tsv)
  - Run indexing across modalities (EEG, ECG, EMG, MOV)
  - Event annotation inspection (from *_events.tsv)
  - Multimodal linkage preserving genuine participant/run relationships.
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any

import config

SEIZEIT2_ROOT = Path(config.SEIZEIT2_DIR)
MODALITY_DIRS = {"eeg": "eeg", "ecg": "ecg", "emg": "emg", "mov": "mov"}
_RUN_RE = re.compile(r"_run-(\d+)_")


def _is_real_edf(path: Path | str) -> bool:
    """Return True if path points to a genuine, non-stub EDF recording."""
    p = Path(path)
    return p.is_file() and p.stat().st_size > 1024


def _run_number(path: Path | str) -> int | None:
    match = _RUN_RE.search(Path(path).name)
    return int(match.group(1)) if match else None


def load_participants_table() -> list[dict[str, str]]:
    """Read the real participants.tsv file from SeizeIT2."""
    tsv_path = SEIZEIT2_ROOT / "participants.tsv"
    if not tsv_path.is_file():
        from data.download_data import ensure_dataset_metadata
        ensure_dataset_metadata()
    if not tsv_path.is_file():
        return []

    participants = []
    try:
        with open(tsv_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                participants.append(dict(row))
    except Exception:
        pass
    return participants


def subject_events(subject_id: str) -> list[dict[str, Any]]:
    """Return all annotated events for a subject across all runs."""
    session_dir = SEIZEIT2_ROOT / subject_id / "ses-01"
    eeg_dir = session_dir / "eeg"
    if not eeg_dir.is_dir():
        return []

    events: list[dict[str, Any]] = []
    for evt_path in sorted(eeg_dir.glob("*_events.tsv")):
        run = _run_number(evt_path)
        if run is None:
            continue
        try:
            with open(evt_path, "r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                for row in reader:
                    item = dict(row)
                    item["run"] = run
                    item["subject_id"] = subject_id
                    try:
                        item["onset"] = float(item.get("onset", 0.0))
                    except (ValueError, TypeError):
                        item["onset"] = 0.0
                    try:
                        item["duration"] = float(item.get("duration", 0.0))
                    except (ValueError, TypeError):
                        item["duration"] = 0.0
                    try:
                        item["recordingDuration"] = float(item.get("recordingDuration", 0.0))
                    except (ValueError, TypeError):
                        item["recordingDuration"] = 0.0
                    events.append(item)
        except Exception:
            continue
    return events


def seizeit2_runs(subject_id: str) -> list[dict[str, Any]]:
    """Inspect all runs for a participant and report available modalities."""
    session_dir = SEIZEIT2_ROOT / subject_id / "ses-01"
    if not session_dir.is_dir():
        return []

    runs_dict: dict[int, dict[str, Any]] = {}

    # Scan all modality folders
    for mod in ["eeg", "ecg", "emg", "mov"]:
        mod_dir = session_dir / mod
        if not mod_dir.is_dir():
            continue
        for edf_path in mod_dir.glob("*.edf"):
            run = _run_number(edf_path)
            if run is None:
                continue
            if run not in runs_dict:
                runs_dict[run] = {
                    "run": run,
                    "run_label": f"run-{run:02d}",
                    "modalities": {},
                    "events": [],
                    "seizures": [],
                    "duration_seconds": 0.0,
                    "complete": False,
                }
            runs_dict[run]["modalities"][mod] = {
                "path": str(edf_path),
                "filename": edf_path.name,
                "size_bytes": edf_path.stat().st_size,
                "is_real": _is_real_edf(edf_path),
            }

    # Match events
    all_events = subject_events(subject_id)
    for evt in all_events:
        r = evt["run"]
        if r in runs_dict:
            runs_dict[r]["events"].append(evt)
            if str(evt.get("eventType", "")).startswith("sz"):
                runs_dict[r]["seizures"].append(evt)
            if evt.get("recordingDuration", 0.0) > runs_dict[r]["duration_seconds"]:
                runs_dict[r]["duration_seconds"] = evt["recordingDuration"]

    # Mark completeness (all 4 modalities present and real)
    for r, data in runs_dict.items():
        mods = data["modalities"]
        data["complete"] = all(
            mod in mods and mods[mod]["is_real"]
            for mod in ["eeg", "ecg", "emg", "mov"]
        )

    return sorted(runs_dict.values(), key=lambda x: x["run"])


def seizeit2_subjects() -> list[dict[str, Any]]:
    """Return a catalog of all SeizeIT2 participants with local availability."""
    participants = load_participants_table()
    catalog = []

    for p in participants:
        sub_id = p.get("participant_id") or p.get("participant")
        if not sub_id:
            continue
        sex_code = p.get("sex", "n/a").lower()
        sex = "Female" if sex_code in ("f", "female") else ("Male" if sex_code in ("m", "male") else "Unspecified")

        runs = seizeit2_runs(sub_id)
        total_runs = len(runs)
        complete_runs = sum(1 for r in runs if r["complete"])
        seizures = [sz for r in runs for sz in r["seizures"]]
        monitored_hours = sum(r["duration_seconds"] for r in runs) / 3600.0

        catalog.append({
            "subject_id": sub_id,
            "sex": sex,
            "sex_code": sex_code,
            "runs_count": total_runs,
            "runs_list": [{"run": r["run"], "run_label": r["run_label"], "seizure_count": len(r["seizures"]), "complete": r["complete"]} for r in runs],
            "complete_runs": complete_runs,
            "seizure_count": len(seizures),
            "seizures": seizures,
            "monitored_hours": round(monitored_hours, 1),
            "complete": complete_runs > 0 or (total_runs > 0 and any(r["modalities"].get("eeg", {}).get("is_real") for r in runs)),
            "local_ready": any(r["modalities"].get("eeg", {}).get("is_real") for r in runs),
        })

    return catalog


def selected_seizeit2_subject(subject_id: str) -> dict[str, Any]:
    """Return the complete profile for a single SeizeIT2 subject."""
    subjects = {s["subject_id"]: s for s in seizeit2_subjects()}
    if subject_id not in subjects:
        raise KeyError(f"Subject {subject_id} not found in SeizeIT2 registry.")
    subject = dict(subjects[subject_id])
    subject["runs"] = seizeit2_runs(subject_id)
    return subject


def dataset_catalog() -> list[dict[str, Any]]:
    """Return the summary catalog of connected datasets."""
    subjects = seizeit2_subjects()
    local_ready = sum(1 for s in subjects if s["local_ready"])
    total_sz = sum(s["seizure_count"] for s in subjects)

    return [
        {
            "id": "ds005873",
            "name": "SeizeIT2 (OpenNeuro ds005873)",
            "description": "Wearable Behind-the-Ear EEG, ECG, EMG and Accelerometry Dataset of Patients with Focal Epilepsy.",
            "status": f"Connected ({len(subjects)} subjects, {local_ready} downloaded locally, {total_sz} annotated seizures)",
            "modalities": ["Wearable EEG (256 Hz)", "ECG (256 Hz)", "EMG (256 Hz)", "Movement / Accelerometry (25 Hz)", "Clinical Seizure Annotations"],
            "url": "https://openneuro.org/datasets/ds005873",
            "repository": "https://github.com/OpenNeuroDatasets/ds005873",
            "subjects_count": len(subjects),
            "local_count": local_ready,
        }
    ]
