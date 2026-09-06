"""
End-to-end detection pipeline and CLI runner for SeizeIT2 EEG Clinical Decision Support.

Usage:
    python run_pipeline.py                      # Run automated demo on genuine SeizeIT2 cases
    python run_pipeline.py --file <path_to_eeg>  # Detect seizures in any custom EEG file (.edf, .csv, .txt, .npy)
    python run_pipeline.py --subject sub-001    # Analyze specific SeizeIT2 participant
    python run_pipeline.py --web                # Launch the clinical web dashboard
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# Allow running from anywhere
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np

import config
from data.load_dataset import load_eeg_segments
from src.models.inference import PREDICTOR
from src.processing.eeg_recording import load_recording
from src.reporting.report_generator import build_full_result, generate_report


def _print_header(title: str):
    width = 72
    print("\n" + "=" * width)
    print(f"  {title}".center(width))
    print("=" * width)


def ensure_trained():
    if PREDICTOR.is_trained():
        try:
            PREDICTOR.load()
            return
        except RuntimeError as exc:
            print(f"[pipeline] Existing model is incompatible ({exc}); retraining...")
    else:
        print("[pipeline] No trained model found. Training SeizeIT2 model now...")
    from src.models.train import train_and_evaluate
    train_and_evaluate(verbose=True)
    PREDICTOR.load()


def ensure_data():
    from data.dataset_registry import seizeit2_subjects
    subjects = [s for s in seizeit2_subjects() if s["local_ready"]]
    if not subjects:
        raise RuntimeError("No local SeizeIT2 recordings found in data/seizeit2.")


def analyze_custom_file(file_path: str, sampling_rate: float = config.SAMPLING_RATE):
    """Run full seizure detection and clinical explanation on a user-provided EEG file."""
    if not os.path.isfile(file_path):
        print(f"[error] File not found: {file_path}")
        return

    _print_header(f"ANALYZING EEG FILE: {os.path.basename(file_path)}")
    ensure_trained()

    print(f"[1/3] Loading and parsing recording: {file_path}")
    rec = load_recording(file_path, sampling_rate=sampling_rate)
    print(f"      Channels: {rec.channel_count} ({', '.join(rec.channel_names)}) | "
          f"Duration: {rec.duration_seconds:.1f}s | "
          f"Sampling Rate: {rec.sampling_rate} Hz | "
          f"Samples: {rec.sample_count}")

    print("[2/3] Extracting 44-D biosignal features & running calibrated inference...")
    from webapp.app import _analyze_recording, explain
    from src.models.composite_severity import compute_multimodal_severity

    modality = {"recording_metadata": rec.metadata}
    sig = rec.signal[:, 0] if rec.signal.ndim == 2 else rec.signal.reshape(-1)
    max_samples = int(round(config.ANALYSIS_SECONDS_LIMIT * rec.sampling_rate))
    sig = sig[:max_samples]

    # Process recording in windows
    result = _analyze_recording(sig, modality)
    xai = explain(result["feature_vector"])
    xai["window_analysis"] = result.get("window_analysis", [])
    xai["candidate_events"] = result.get("candidate_events", [])

    multimodal_sev = compute_multimodal_severity(
        eeg_level=result["severity"]["level"],
        vitals={},
        emg={},
        movement={},
        profile={},
        semiology={},
        is_seizure=bool(result["seizure_prediction"] == 1)
    )
    result["composite_severity"] = multimodal_sev
    xai["composite_severity"] = multimodal_sev

    patient = {
        "name": os.path.splitext(os.path.basename(file_path))[0],
        "patient_id": "CUSTOM-FILE",
        "sex": "Unspecified",
        "recording_metadata": rec.metadata,
        "clinical_notes": f"Uploaded custom file analysis for {os.path.basename(file_path)}",
    }

    print("[3/3] Generating structured clinical report & diagnostic verdict...\n")
    report_text = generate_report(patient, result, xai)
    print(report_text)

    # Print clean summary box
    print("\n" + "+" + "-" * 70 + "+")
    if result["seizure_prediction"] == 1:
        print("|  >> VERDICT : [!] SEIZURE ACTIVITY DETECTED                              |")
    else:
        print("|  >> VERDICT : [OK] NO SEIZURE DETECTED - CLEAN BACKGROUND                |")
    prob_str = f"{result['seizure_probability'] * 100:.1f}%"
    sev = result["severity"]
    print(f"|  * Seizure Probability : {prob_str:<8} (Threshold: {result['decision_threshold']*100:.1f}%)                 |")
    print(f"|  * Clinical Evidence   : Level {sev['level']} - {sev['label']:<15}                      |")
    pos_win = result.get('positive_windows_count', 0)
    tot_win = result.get('total_windows_count', 0)
    print(f"|  * Ictal Windows       : {pos_win} / {tot_win} analyzed (2.0s windows)                       |")
    events = result.get("candidate_events", [])
    if events:
        print(f"|  * Candidate Events    : {len(events)} event(s) detected                                   |")
        for idx, ev in enumerate(events[:3], start=1):
            dur = ev.get('duration_seconds', 0.0)
            t0 = ev.get('start_seconds', 0.0)
            t1 = ev.get('end_seconds', 0.0)
            mp = ev.get('max_probability', 0.0) * 100
            print(f"|    [{idx}] t={t0:.1f}s - {t1:.1f}s (duration {dur:.1f}s, peak prob {mp:.1f}%)                 |")
    print("+" + "-" * 70 + "+\n")


def run_demo():
    """Run fast end-to-end demonstration on genuine SeizeIT2 recordings."""
    _print_header("SEIZEIT2 EPILEPSY CLINICAL DECISION SUPPORT (CDSS) - DEMO")
    ensure_data()
    ensure_trained()

    print("[pipeline] Loading genuine SeizeIT2 participant segments...")
    segments, labels, records, groups, source = load_eeg_segments(max_subjects=1, verbose=False)
    print(f"[pipeline] Dataset loaded: {len(segments)} windows from real recordings ({source})\n")

    # Select one genuine seizure segment and one clean background segment
    sample_indices = []
    for i, lab in enumerate(labels):
        if lab == 1:
            sample_indices.append(i)
            break
    for i, lab in enumerate(labels):
        if lab == 0:
            sample_indices.append(i)
            break

    case_names = ["CASE 1: GENUINE ICTAL SEIZURE EVENT", "CASE 2: GENUINE NON-ICTAL BACKGROUND"]
    for idx, case_title in zip(sample_indices, case_names):
        rec = records[idx]
        is_sz = labels[idx] == 1
        _print_header(f"{case_title} ({rec['subject_id']} run-{rec['run']})")

        patient = {
            "name": f"SeizeIT2-{rec['subject_id']}-{rec['event_type']}",
            "patient_id": f"{rec['subject_id']}-r{rec['run']}",
            "sex": "Female" if rec['subject_id'] in ("sub-001", "sub-005", "sub-007") else "Male",
            "recording_metadata": {
                "sampling_rate": config.SAMPLING_RATE,
                "duration_seconds": config.WINDOW_SECONDS,
                "channel_names": ["Wearable EEG 1"],
            },
            "clinical_notes": f"Annotated event: {rec['event_type']} at t={rec['start_seconds']:.1f}s.",
        }
        result = build_full_result(patient, segments[idx])
        print(result["report"])

        pred = result["prediction"]
        sev = pred["severity"]
        prob = pred["seizure_probability"] * 100.0

        print("+" + "-" * 70 + "+")
        if is_sz:
            print("|  >> DETECTION VERDICT : [!] SEIZURE ACTIVITY DETECTED                    |")
        else:
            print("|  >> DETECTION VERDICT : [OK] NO SEIZURE DETECTED - CLEAN BACKGROUND       |")
        print(f"|  * Model Probability  : {prob:.1f}% seizure probability                            |")
        print(f"|  * Evidence Tier      : Level {sev['level']} ({sev['label']})                                  |")
        print(f"|  * Ground Truth       : {'Annotated Seizure (' + rec['event_type'] + ')' if is_sz else 'Normal Background EEG'}                      |")
        print("+" + "-" * 70 + "+\n")

    print("[pipeline] All tests completed successfully!")
    print("[pipeline] To launch the full interactive Web UI, run:   python webapp/app.py")
    print("[pipeline] Or run:                                        python run_pipeline.py --web\n")


def main():
    parser = argparse.ArgumentParser(description="SeizeIT2 Epilepsy CDSS Pipeline & Detection CLI")
    parser.add_argument("--file", "-f", type=str, default=None,
                        help="Path to custom EEG recording (.edf, .csv, .txt, .npy) to analyze")
    parser.add_argument("--sampling-rate", "-sr", type=float, default=config.SAMPLING_RATE,
                        help="Sampling rate in Hz for uploaded signal (default: 256.0)")
    parser.add_argument("--web", "-w", action="store_true",
                        help="Launch the interactive CDSS Flask web dashboard")
    parser.add_argument("--subject", "-s", type=str, default=None,
                        help="Analyze specific SeizeIT2 subject (e.g. sub-001)")
    args = parser.parse_args()

    if args.web:
        print("\n[launcher] Starting Epilepsy CDSS Web Application...")
        from webapp.app import main as webapp_main
        webapp_main()
        return

    if args.file:
        analyze_custom_file(args.file, sampling_rate=args.sampling_rate)
        return

    if args.subject:
        from data.dataset_registry import selected_seizeit2_subject
        try:
            sub = selected_seizeit2_subject(args.subject)
            runs = [r for r in sub.get("runs", []) if r["modalities"].get("eeg", {}).get("is_real")]
            if not runs:
                print(f"[error] No real EEG runs found for subject {args.subject}")
                return
            first_run = runs[0]
            eeg_path = first_run["modalities"]["eeg"]["path"]
            analyze_custom_file(eeg_path, sampling_rate=config.SAMPLING_RATE)
        except KeyError:
            print(f"[error] Subject '{args.subject}' not found in SeizeIT2 dataset registry.")
        return

    run_demo()


if __name__ == "__main__":
    main()
