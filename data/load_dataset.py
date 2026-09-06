"""
Load real SeizeIT2 EEG segments for model training, evaluation, and benchmarking.

Extracts genuine ictal (seizure, label=1) and non-ictal (background/interictal, label=0)
fixed 2-second windows (512 samples @ 256 Hz) directly from real SeizeIT2 EDF recordings
and BIDS event annotations.

Preserves participant-level grouping so cross-validation and evaluation are strictly
participant-disjoint.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import mne
import numpy as np

import config
from data.dataset_registry import (SEIZEIT2_ROOT, _is_real_edf, _run_number,
                                   seizeit2_runs, seizeit2_subjects)


def _load_run_eeg_raw(edf_path: Path) -> tuple[np.ndarray, float]:
    """Read raw EEG array from EDF file using mne."""
    raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    data = raw.get_data(picks=[0])  # shape (1, n_samples)
    return data, sfreq


def _get_cache_path() -> tuple[str, str]:
    cache_dir = os.path.join(config.MODELS_DIR, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    npz_path = os.path.join(cache_dir, "seizeit2_segments.npz")
    json_path = os.path.join(cache_dir, "seizeit2_records.json")
    return npz_path, json_path


def load_eeg_segments(max_subjects: int | None = config.MAX_DATASET_SUBJECTS,
                      window_sec: float = config.WINDOW_SECONDS,
                      overlap: float = config.WINDOW_OVERLAP,
                      verbose: bool = True) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], np.ndarray, str]:
    """
    Extract fixed-length EEG windows from all available real SeizeIT2 recordings.

    Returns:
      segments: np.ndarray of shape (N, 512)
      labels: np.ndarray of shape (N,) with 1 for ictal and 0 for non-ictal
      records: list of metadata dicts per segment (subject_id, run, t_start, event_type)
      groups: np.ndarray of shape (N,) containing subject_id for participant-disjoint splits
      source: str describing the data origin ("SeizeIT2 (OpenNeuro ds005873)")
    """
    npz_cache, json_cache = _get_cache_path()
    source_str = "SeizeIT2 (OpenNeuro ds005873)"

    # Fast cache path: load instantly from pre-extracted cache if available
    if os.path.exists(npz_cache) and os.path.exists(json_cache):
        try:
            with np.load(npz_cache, allow_pickle=True) as data:
                segments_arr = data["segments"]
                labels_arr = data["labels"]
                groups_arr = data["groups"]
            with open(json_cache, "r", encoding="utf-8") as fh:
                all_records = json.load(fh)

            if max_subjects is not None:
                unique_subs = list(dict.fromkeys(groups_arr))[:max_subjects]
                mask = np.isin(groups_arr, unique_subs)
                segments_arr = segments_arr[mask]
                labels_arr = labels_arr[mask]
                groups_arr = groups_arr[mask]
                all_records = [r for r, m in zip(all_records, mask) if m]

            if verbose:
                pos = int(np.sum(labels_arr))
                neg = len(labels_arr) - pos
                unique_subs_count = len(np.unique(groups_arr))
                print(f"Loaded {len(segments_arr)} segments from {unique_subs_count} participants "
                      f"(seizure={pos}, non-seizure={neg}) from {source_str} [cached]")
            return segments_arr, labels_arr, all_records, groups_arr, source_str
        except Exception:
            pass  # Fall back to raw extraction if cache is corrupted

    subjects = [s for s in seizeit2_subjects() if s["local_ready"]]
    if not subjects:
        raise RuntimeError("No local SeizeIT2 recordings found in data/seizeit2.")

    if max_subjects is not None:
        subjects = subjects[:max_subjects]

    target_window_samples = int(round(window_sec * config.SAMPLING_RATE))
    step_samples = max(1, int(round(target_window_samples * (1.0 - overlap))))

    all_segments: list[np.ndarray] = []
    all_labels: list[int] = []
    all_records: list[dict[str, Any]] = []
    all_groups: list[str] = []

    for sub in subjects:
        sub_id = sub["subject_id"]
        runs = seizeit2_runs(sub_id)

        for r_info in runs:
            eeg_info = r_info["modalities"].get("eeg")
            if not eeg_info or not eeg_info.get("is_real"):
                continue

            edf_path = Path(eeg_info["path"])
            try:
                raw_data, sfreq = _load_run_eeg_raw(edf_path)
            except Exception as exc:
                if verbose:
                    print(f"  [warn] Could not read {edf_path.name}: {exc}")
                continue

            if raw_data.size == 0 or raw_data.shape[1] < target_window_samples:
                continue

            # Use primary EEG channel (Channel 0)
            eeg_channel = raw_data[0]
            # Resample if not exactly SAMPLING_RATE
            if abs(sfreq - config.SAMPLING_RATE) > 0.5:
                from scipy.signal import resample
                num_target = int(round(len(eeg_channel) * config.SAMPLING_RATE / sfreq))
                eeg_channel = resample(eeg_channel, num_target)

            total_samples = len(eeg_channel)
            events = r_info["events"]
            seizures = [e for e in events if str(e.get("eventType", "")).startswith("sz")]

            # Create an ictal mask over the recording
            ictal_mask = np.zeros(total_samples, dtype=bool)
            for sz in seizures:
                start_samp = max(0, int(round(sz["onset"] * config.SAMPLING_RATE)))
                end_samp = min(total_samples, int(round((sz["onset"] + sz["duration"]) * config.SAMPLING_RATE)))
                if end_samp > start_samp:
                    ictal_mask[start_samp:end_samp] = True

            # Extract ictal windows (from seizure intervals)
            ictal_count = 0
            for sz in seizures:
                start_samp = max(0, int(round(sz["onset"] * config.SAMPLING_RATE)))
                end_samp = min(total_samples, int(round((sz["onset"] + sz["duration"]) * config.SAMPLING_RATE)))
                for win_start in range(start_samp, end_samp - target_window_samples + 1, step_samples):
                    win_end = win_start + target_window_samples
                    chunk = eeg_channel[win_start:win_end]
                    if len(chunk) == target_window_samples and np.all(np.isfinite(chunk)):
                        all_segments.append(chunk)
                        all_labels.append(1)
                        all_groups.append(sub_id)
                        all_records.append({
                            "subject_id": sub_id,
                            "run": r_info["run"],
                            "start_seconds": win_start / config.SAMPLING_RATE,
                            "end_seconds": win_end / config.SAMPLING_RATE,
                            "event_type": sz.get("eventType", "seizure"),
                            "is_seizure": True,
                        })
                        ictal_count += 1

            # Extract non-ictal windows from clean background intervals
            # Sample balanced amount of non-ictal background from the run
            non_ictal_starts = []
            for win_start in range(0, total_samples - target_window_samples + 1, step_samples * 2):
                win_end = win_start + target_window_samples
                # Must be completely outside any seizure margin (60s before or after)
                margin_samples = int(30 * config.SAMPLING_RATE)
                check_start = max(0, win_start - margin_samples)
                check_end = min(total_samples, win_end + margin_samples)
                if not np.any(ictal_mask[check_start:check_end]):
                    non_ictal_starts.append(win_start)

            # Keep a healthy ratio of background
            max_bg = max(15, ictal_count * 3) if ictal_count > 0 else 30
            if len(non_ictal_starts) > max_bg:
                step_bg = len(non_ictal_starts) // max_bg
                non_ictal_starts = non_ictal_starts[::step_bg][:max_bg]

            for win_start in non_ictal_starts:
                win_end = win_start + target_window_samples
                chunk = eeg_channel[win_start:win_end]
                if len(chunk) == target_window_samples and np.all(np.isfinite(chunk)):
                    all_segments.append(chunk)
                    all_labels.append(0)
                    all_groups.append(sub_id)
                    all_records.append({
                        "subject_id": sub_id,
                        "run": r_info["run"],
                        "start_seconds": win_start / config.SAMPLING_RATE,
                        "end_seconds": win_end / config.SAMPLING_RATE,
                        "event_type": "bckg",
                        "is_seizure": False,
                    })

    if not all_segments:
        raise RuntimeError("No valid EEG segments could be extracted from SeizeIT2.")

    segments_arr = np.asarray(all_segments, dtype=np.float64)
    labels_arr = np.asarray(all_labels, dtype=int)
    groups_arr = np.asarray(all_groups, dtype=object)

    if verbose:
        pos = int(np.sum(labels_arr))
        neg = len(labels_arr) - pos
        unique_subs = len(np.unique(groups_arr))
        print(f"Loaded {len(segments_arr)} segments from {unique_subs} participants "
              f"(seizure={pos}, non-seizure={neg}) from {source_str}")

    # Cache dataset for instant subsequent loads
    try:
        np.savez_compressed(npz_cache, segments=segments_arr, labels=labels_arr, groups=groups_arr)
        with open(json_cache, "w", encoding="utf-8") as fh:
            json.dump(all_records, fh)
    except Exception:
        pass

    return segments_arr, labels_arr, all_records, groups_arr, source_str


def load_dataset(verbose: bool = True, max_subjects: int | None = config.MAX_DATASET_SUBJECTS):
    """Convenience alias returning (segments, labels, records, groups, source)."""
    return load_eeg_segments(max_subjects=max_subjects, verbose=verbose)
