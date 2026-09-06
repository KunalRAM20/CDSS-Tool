"""
Downloader for the real SeizeIT2 dataset (OpenNeuro ds005873).

Fetches genuine BIDS dataset files directly from OpenNeuro's public S3 storage
and GitHub dataset repository:
  - participants.tsv & participants.json
  - dataset_description.json
  - sub-XXX/ses-01/{eeg,ecg,emg,mov}/*.edf
  - sub-XXX/ses-01/{eeg,ecg,emg,mov}/*_events.tsv
  - sub-XXX/ses-01/{eeg,ecg,emg,mov}/*.json (sidecars)
"""
from __future__ import annotations

import csv
import io
import os
import sys
import time
from pathlib import Path

import requests

import config

OPENNEURO_S3_BASE = "https://s3.amazonaws.com/openneuro.org/ds005873"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/OpenNeuroDatasets/ds005873/main"

DEFAULT_TRAIN_SUBJECTS = (
    "sub-001",
    "sub-002",
    "sub-003",
    "sub-004",
    "sub-006",
    "sub-007",
    "sub-008",
    "sub-010",
    "sub-011",
    "sub-012",
    "sub-013",
)


def download_file(
    url: str,
    dest_path: str | Path,
    min_size: int = 10,
    max_retries: int = 3,
) -> bool:
    """Download a file with streaming and retry logic."""
    dest = Path(dest_path)
    if dest.is_file() and dest.stat().st_size >= min_size:
        return True

    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest.with_suffix(".tmp")

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, stream=True, timeout=30)
            if resp.status_code == 404:
                try:
                    if temp_path.is_file():
                        temp_path.unlink()
                except OSError:
                    pass
                return False
            resp.raise_for_status()

            with open(temp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)

            if temp_path.stat().st_size < min_size:
                raise ValueError("Downloaded file is smaller than expected minimum size")

            temp_path.replace(dest)
            return True
        except Exception as exc:
            if attempt == max_retries:
                print(f"  [warn] Failed to download {url}: {exc}")
            time.sleep(1)
        finally:
            try:
                if temp_path.is_file():
                    temp_path.unlink()
            except OSError:
                pass
    return False


def ensure_dataset_metadata() -> Path:
    """Ensure root BIDS metadata files are downloaded."""
    root = Path(config.SEIZEIT2_DIR)
    root.mkdir(parents=True, exist_ok=True)

    tsv_path = root / "participants.tsv"
    if not tsv_path.is_file() or tsv_path.stat().st_size < 100:
        download_file(f"{GITHUB_RAW_BASE}/participants.tsv", tsv_path)

    json_path = root / "participants.json"
    if not json_path.is_file():
        download_file(f"{GITHUB_RAW_BASE}/participants.json", json_path)

    desc_path = root / "dataset_description.json"
    if not desc_path.is_file():
        download_file(f"{GITHUB_RAW_BASE}/dataset_description.json", desc_path)

    return root


def download_subject_metadata(subject_id: str, max_runs: int = 10) -> list[int]:
    """Download all event TSV and JSON sidecars for a subject to map runs."""
    ensure_dataset_metadata()
    root = Path(config.SEIZEIT2_DIR)
    session_dir = root / subject_id / "ses-01"

    available_runs = []
    for r in range(1, max_runs + 1):
        run_str = f"run-{r:02d}"
        eeg_events_name = f"{subject_id}_ses-01_task-szMonitoring_{run_str}_events.tsv"
        dest_evt = session_dir / "eeg" / eeg_events_name
        url_evt = f"{GITHUB_RAW_BASE}/{subject_id}/ses-01/eeg/{eeg_events_name}"

        if download_file(url_evt, dest_evt):
            available_runs.append(r)
            for mod in ("eeg", "ecg", "emg", "mov"):
                mod_json = f"{subject_id}_ses-01_task-szMonitoring_{run_str}_{mod}.json"
                url_json = f"{GITHUB_RAW_BASE}/{subject_id}/ses-01/{mod}/{mod_json}"
                download_file(url_json, session_dir / mod / mod_json)

    return available_runs


def download_subject_run(
    subject_id: str,
    run_idx: int,
    modalities: list[str] | None = None,
) -> dict[str, Path]:
    """Download the actual EDF recordings and metadata for one subject run."""
    root = Path(config.SEIZEIT2_DIR)
    session_dir = root / subject_id / "ses-01"
    if not modalities:
        modalities = ["eeg", "ecg", "emg", "mov"]

    run_str = f"run-{run_idx:02d}"
    downloaded = {}

    eeg_events_name = f"{subject_id}_ses-01_task-szMonitoring_{run_str}_events.tsv"
    download_file(
        f"{GITHUB_RAW_BASE}/{subject_id}/ses-01/eeg/{eeg_events_name}",
        session_dir / "eeg" / eeg_events_name,
    )

    for mod in modalities:
        edf_name = f"{subject_id}_ses-01_task-szMonitoring_{run_str}_{mod}.edf"
        json_name = f"{subject_id}_ses-01_task-szMonitoring_{run_str}_{mod}.json"
        dest_edf = session_dir / mod / edf_name
        dest_json = session_dir / mod / json_name

        download_file(f"{GITHUB_RAW_BASE}/{subject_id}/ses-01/{mod}/{json_name}", dest_json)
        success = download_file(
            f"{OPENNEURO_S3_BASE}/{subject_id}/ses-01/{mod}/{edf_name}",
            dest_edf,
            min_size=1024,
        )
        if success:
            downloaded[mod] = dest_edf

    return downloaded


def _sync_one_subject(
    sub: str,
    runs_per_subject: int,
    current_idx: int,
    total_count: int,
) -> tuple[str, int]:
    """Synchronize one subject's metadata and runs."""
    try:
        runs = download_subject_metadata(sub, max_runs=10)
        session_dir = Path(config.SEIZEIT2_DIR) / sub / "ses-01"
        annotated_runs = []
        clean_runs = []

        for r in runs:
            evt_file = (
                session_dir
                / "eeg"
                / f"{sub}_ses-01_task-szMonitoring_run-{r:02d}_events.tsv"
            )
            if evt_file.is_file():
                try:
                    text = evt_file.read_text(encoding="utf-8")
                    if "sz" in text:
                        annotated_runs.append(r)
                    else:
                        clean_runs.append(r)
                except Exception:
                    clean_runs.append(r)
            else:
                clean_runs.append(r)

        target_runs = (annotated_runs + clean_runs)[:runs_per_subject]
        downloaded_count = 0
        for r in target_runs:
            res = download_subject_run(sub, r)
            if res:
                downloaded_count += 1

        print(f"  [{current_idx}/{total_count}] {sub}: {downloaded_count} run(s) synchronized.")
        return (sub, downloaded_count)
    except Exception as exc:
        print(f"  [{current_idx}/{total_count}] {sub}: download error ({exc})")
        return (sub, 0)


def download_all(
    subjects: list[str] | None = None,
    runs_per_subject: int = 2,
    max_workers: int = 6,
) -> dict[str, int]:
    """Ensure SeizeIT2 metadata and subject runs are downloaded in parallel."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    ensure_dataset_metadata()

    if subjects is None:
        if "--all" in sys.argv or "-a" in sys.argv:
            tsv = Path(config.SEIZEIT2_DIR) / "participants.tsv"
            all_subs = []
            if tsv.is_file():
                with open(tsv, "r", encoding="utf-8", errors="replace") as f:
                    for row in csv.DictReader(f, delimiter="\t"):
                        p_id = row.get("participant_id")
                        if p_id:
                            all_subs.append(p_id)
            if not all_subs:
                all_subs = [f"sub-{i:03d}" for i in range(1, 126)]
            subjects = all_subs
        else:
            subjects = list(DEFAULT_TRAIN_SUBJECTS)

    total = len(subjects)
    print(f"Downloading SeizeIT2 dataset ({total} subjects, parallel workers={max_workers})...")
    summary = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_sync_one_subject, sub, runs_per_subject, idx, total): sub
            for idx, sub in enumerate(subjects, 1)
        }
        for future in as_completed(futures):
            sub, count = future.result()
            summary[sub] = count

    print(f"\nSuccessfully synchronized {len(summary)} subjects ({sum(summary.values())} runs).")
    return summary


if __name__ == "__main__":
    download_all()
