"""
Test the seizure detection pipeline with a newly generated multi-participant EEG dataset.
Evaluates all models, calibrates the winner, evaluates on unseen test participants,
and provides a detailed inspection of how models produce seizure results.
"""
from __future__ import annotations

import os
import sys
import json
import numpy as np
from pathlib import Path

# Ensure root directory is on sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config
from src.preprocessing.feature_extraction import (
    FEATURE_NAMES, extract_features, extract_feature_matrix, features_to_dict
)
from src.models.classical import build_all_classical
from src.models.calibrated import fit_calibrated, CalibratedProbModel
from src.models.train import _grouped_three_way, _choose_threshold, _max_balanced_threshold, _rank_metrics, _threshold_metrics
from sklearn.model_selection import GroupKFold
from sklearn.base import clone
from sklearn.metrics import brier_score_loss


def generate_new_eeg_dataset(n_subjects=6, segments_per_subject=50, random_seed=42):
    """
    Generate a clinically realistic synthetic EEG dataset.
    Features:
      - 256 Hz sampling rate, 2.0s windows (512 samples each).
      - Multi-subject cohort with subject-level variations.
      - Realistic non-ictal (background) and ictal (seizure) patterns.
    """
    np.random.seed(random_seed)
    fs = int(config.SAMPLING_RATE)
    duration = config.WINDOW_SECONDS
    n_samples = int(fs * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False)

    all_segments = []
    all_labels = []
    all_groups = []
    records = []

    print(f"[dataset] Generating new dataset: {n_subjects} subjects, {segments_per_subject} segments/subject...")

    for sub_idx in range(1, n_subjects + 1):
        sub_id = f"Patient_{sub_idx:02d}"
        # Subject-specific baseline variance
        sub_noise_level = np.random.uniform(10.0, 18.0)
        sub_alpha_freq = np.random.uniform(9.0, 11.5)

        # 30% seizure, 70% non-seizure per subject
        n_seizures = int(segments_per_subject * 0.3)
        n_background = segments_per_subject - n_seizures
        labels = [1] * n_seizures + [0] * n_background
        np.random.shuffle(labels)

        for seg_idx, is_sz in enumerate(labels):
            if is_sz == 1:
                # --- SEIZURE PATTERN (Ictal) ---
                # 1. 3 Hz rhythmic spike-and-wave discharges
                spike_wave = 80.0 * (np.sin(2 * np.pi * 3.0 * t) + 0.6 * np.sin(2 * np.pi * 6.0 * t))
                # Add sharp spikes (spiky non-linearity)
                spikes = 60.0 * np.exp(-((t % 0.333 - 0.05) ** 2) / 0.0004)
                # 2. Delta slowing (1.5 Hz high amplitude)
                delta_slow = 40.0 * np.sin(2 * np.pi * 1.5 * t + np.random.uniform(0, np.pi))
                # 3. High-frequency paroxysmal fast activity (ictal beta/gamma, 25 Hz)
                ictal_fast = 25.0 * np.sin(2 * np.pi * 25.0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t))
                # 4. Background noise
                noise = np.random.normal(0, sub_noise_level * 0.8, n_samples)

                sig = spike_wave + spikes + delta_slow + ictal_fast + noise
                event_type = "seizure_spike_wave"
            else:
                # --- NON-SEIZURE PATTERN (Background / Interictal) ---
                # 1. Standard posterior alpha rhythm (8-12 Hz) with low amplitude (15-25 uV)
                alpha = 18.0 * np.sin(2 * np.pi * sub_alpha_freq * t + np.random.uniform(0, 2 * np.pi))
                # 2. Low-amplitude beta (18 Hz, ~5 uV)
                beta = 5.0 * np.sin(2 * np.pi * 18.0 * t)
                # 3. Baseline 1/f-like noise
                noise = np.cumsum(np.random.normal(0, sub_noise_level * 0.3, n_samples))
                noise = noise - np.mean(noise)
                # 4. Occasional benign non-seizure artifact (e.g. eye blink or muscle jitter)
                if np.random.rand() < 0.2:
                    artifact = 35.0 * np.exp(-((t - np.random.uniform(0.5, 1.5)) ** 2) / 0.04)
                else:
                    artifact = 0.0

                sig = alpha + beta + noise + artifact
                event_type = "background_normal"

            all_segments.append(sig)
            all_labels.append(is_sz)
            all_groups.append(sub_id)
            records.append({
                "subject_id": sub_id,
                "segment_idx": seg_idx,
                "is_seizure": bool(is_sz),
                "event_type": event_type
            })

    segments_arr = np.asarray(all_segments, dtype=np.float64)
    labels_arr = np.asarray(all_labels, dtype=int)
    groups_arr = np.asarray(all_groups, dtype=object)

    save_path = os.path.join(config.DATA_DIR, "new_synthetic_dataset.npz")
    np.savez_compressed(save_path, segments=segments_arr, labels=labels_arr, groups=groups_arr)
    print(f"[dataset] Saved new dataset to {save_path}")
    print(f"[dataset] Total segments: {len(labels_arr)} (Seizure={sum(labels_arr)}, Non-seizure={len(labels_arr)-sum(labels_arr)}) across {n_subjects} subjects.")

    return segments_arr, labels_arr, groups_arr, records


def run_model_comparison_and_testing():
    # Step 1: Generate dataset
    segments, labels, groups, records = generate_new_eeg_dataset(
        n_subjects=6, segments_per_subject=50, random_seed=42
    )

    # Step 2: Feature extraction
    print("\n[features] Extracting 44 EEG features across all segments...")
    X_feat = extract_feature_matrix(segments, preprocess=True)
    print(f"[features] Extracted feature matrix shape: {X_feat.shape} ({len(FEATURE_NAMES)} features)")

    # Step 3: Participant-disjoint split
    unique_subs = np.unique(groups)
    # Train: Patient 1, 2, 3, 4 (4 subjects)
    # Calib: Patient 5 (1 subject)
    # Test : Patient 6 (1 subject)
    train_subs = unique_subs[:4]
    calib_subs = unique_subs[4:5]
    test_subs = unique_subs[5:]

    train_idx = np.where(np.isin(groups, train_subs))[0]
    calib_idx = np.where(np.isin(groups, calib_subs))[0]
    test_idx = np.where(np.isin(groups, test_subs))[0]

    print(f"\n[split] Participant-Disjoint Split:")
    print(f"  TRAIN       : {len(train_idx)} segments from {list(train_subs)}")
    print(f"  CALIBRATION : {len(calib_idx)} segments from {list(calib_subs)}")
    print(f"  TEST        : {len(test_idx)} segments from {list(test_subs)}")

    X_train, y_train = X_feat[train_idx], labels[train_idx]
    X_calib, y_calib = X_feat[calib_idx], labels[calib_idx]
    X_test, y_test = X_feat[test_idx], labels[test_idx]

    # Step 4: Model Training & Evaluation
    models = build_all_classical()
    results = {}
    fitted_models = {}

    print("\n" + "=" * 80)
    print(f"{'Model':<18} | {'CV PR-AUC':<10} | {'Cal PR-AUC':<10} | {'Cal ROC-AUC':<11} | {'Cal BalAcc':<10}")
    print("-" * 80)

    for name, model in models.items():
        # 3-fold GroupKFold within Train set
        gkf = GroupKFold(n_splits=3)
        cv_scores = []
        for fit_i, val_i in gkf.split(X_train, y_train, groups[train_idx]):
            cand = clone(model)
            cand.fit(X_train[fit_i], y_train[fit_i])
            p_val = cand.predict_proba(X_train[val_i])[:, 1]
            cv_scores.append(_rank_metrics(y_train[val_i], p_val)["pr_auc"])
        cv_pr_auc = float(np.mean(cv_scores))

        # Fit model on entire train set
        model.fit(X_train, y_train)
        fitted_models[name] = model

        # Evaluate on calibration set
        p_calib = model.predict_proba(X_calib)[:, 1]
        m_cal = _rank_metrics(y_calib, p_calib)
        t_cal = _threshold_metrics(y_calib, p_calib, 0.5)
        m_cal.update(t_cal)
        m_cal["cv_pr_auc"] = cv_pr_auc
        results[name] = m_cal

        print(f"{name:<18} | {cv_pr_auc:<10.4f} | {m_cal['pr_auc']:<10.4f} | {m_cal['roc_auc']:<11.4f} | {m_cal['balanced_accuracy']:<10.4f}")

    print("=" * 80)

    # Step 5: Select best model
    best_name = max(results, key=lambda n: (results[n]["cv_pr_auc"], results[n]["pr_auc"]))
    print(f"\n[winner] Selected best model: {best_name}")

    # Step 6: Probability Calibration
    calibrated_model = fit_calibrated([fitted_models[best_name]], X_calib, y_calib, method="sigmoid")
    p_cal_calibrated = calibrated_model.predict_proba(X_calib)[:, 1]

    # Threshold selection
    opt_thr = _max_balanced_threshold(y_calib, p_cal_calibrated)
    calibrated_model.decision_threshold = opt_thr
    print(f"[calibration] Platt-scaled CalibratedProbModel created. Optimal threshold: {opt_thr:.4f}")

    # Step 7: Test Set Evaluation (Unseen patient: Patient_06)
    p_test = calibrated_model.predict_proba(X_test)[:, 1]
    test_metrics = _rank_metrics(y_test, p_test)
    test_metrics.update(_threshold_metrics(y_test, p_test, opt_thr))
    test_metrics["brier"] = round(float(brier_score_loss(y_test, p_test)), 4)

    print("\n" + "=" * 80)
    print(f"TEST RESULTS ON UNTOUCHED PARTICIPANT ({test_subs[0]}):")
    print("-" * 80)
    print(f"  Accuracy           : {test_metrics['accuracy']:.4f}")
    print(f"  Balanced Accuracy  : {test_metrics['balanced_accuracy']:.4f}")
    print(f"  Sensitivity (Recall): {test_metrics['sensitivity']:.4f}")
    print(f"  Specificity        : {test_metrics['specificity']:.4f}")
    print(f"  Precision (PPV)    : {test_metrics['precision']:.4f}")
    print(f"  ROC-AUC / PR-AUC   : {test_metrics['roc_auc']} / {test_metrics['pr_auc']:.4f}")
    print(f"  Brier Calibration  : {test_metrics['brier']:.4f}")
    print(f"  Confusion Matrix   : {test_metrics['confusion']}")
    print("=" * 80)

    # Step 8: Detailed inspection of HOW models give seizure results
    explain_predictions(calibrated_model, fitted_models[best_name], segments, labels, groups, test_idx)


def explain_predictions(calibrated_model, raw_pipeline, segments, labels, groups, test_idx):
    print("\n" + "#" * 80)
    print("HOW THE MODEL MAKES SEIZURE PREDICTIONS (DETAILED STEP-BY-STEP BREAKDOWN)")
    print("#" * 80)

    # Pick 1 clear seizure and 1 clear non-seizure from test set
    test_seizure_idx = [i for i in test_idx if labels[i] == 1][0]
    test_normal_idx = [i for i in test_idx if labels[i] == 0][0]

    for label_name, idx in [("TRUE SEIZURE SEGMENT", test_seizure_idx), ("NORMAL BACKGROUND SEGMENT", test_normal_idx)]:
        sig = segments[idx]
        actual_label = labels[idx]
        participant = groups[idx]

        print("\n" + "-" * 70)
        print(f"CASE STUDY: {label_name} (Participant: {participant})")
        print("-" * 70)

        # 1. Raw signal metrics
        print("1. Raw Signal Properties:")
        print(f"   - Peak-to-Peak Amplitude : {np.ptp(sig):.2f} uV")
        print(f"   - RMS Amplitude          : {np.sqrt(np.mean(sig**2)):.2f} uV")
        print(f"   - Total Energy           : {np.sum(sig**2):.2f}")

        # 2. Extracted Features
        feat_vec = extract_features(sig, preprocess=True)
        feat_dict = features_to_dict(feat_vec)
        print("\n2. Key Extracted Biomarkers (from 44 features):")
        key_features = [
            "line_length", "energy", "rms", "delta_abs_power", "theta_abs_power",
            "alpha_abs_power", "dwt_d3_energy", "dwt_d4_energy", "higuchi_fd", "kurtosis"
        ]
        for k in key_features:
            print(f"   - {k:<20}: {feat_dict[k]:.4f}")

        # 3. Model Pipeline Transformation
        scaler = raw_pipeline.named_steps["scaler"]
        clf = raw_pipeline.named_steps["clf"]
        scaled_feat = scaler.transform(feat_vec.reshape(1, -1))

        # 4. Raw vs Calibrated Probability
        raw_prob = float(raw_pipeline.predict_proba(feat_vec.reshape(1, -1))[0, 1])
        cal_prob = float(calibrated_model.predict_proba(feat_vec.reshape(1, -1))[0, 1])
        thr = calibrated_model.decision_threshold
        pred_label = int(cal_prob >= thr)

        print("\n3. Probability Computation:")
        print(f"   - Classifier Raw Probability : {raw_prob:.4f}")
        print(f"   - Calibrated Probability     : {cal_prob:.4f}  (via Platt Sigmoid Scaling)")
        print(f"   - Clinical Decision Threshold: {thr:.4f}")
        print(f"   - Final Classification       : {'*** SEIZURE DETECTED ***' if pred_label == 1 else 'NORMAL / NO SEIZURE'}")
        print(f"   - Ground Truth Label         : {'SEIZURE' if actual_label == 1 else 'NORMAL'}")

        # 5. Top Feature Importances (Tree feature importances * scaled feature deviation)
        if hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
            impacts = importances * scaled_feat[0]
            top_positive = np.argsort(-impacts)[:4]
            print("\n4. Top Features Driving the Decision:")
            for rank, feat_i in enumerate(top_positive, 1):
                fname = FEATURE_NAMES[feat_i]
                print(f"   #{rank} {fname:<22} -> Weight: {importances[feat_i]:.4f}, Value: {feat_dict[fname]:.3f}, Z-score: {scaled_feat[0, feat_i]:+.2f}")


if __name__ == "__main__":
    run_model_comparison_and_testing()
