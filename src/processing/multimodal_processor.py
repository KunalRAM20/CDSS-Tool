"""
Real Multimodal Sensor Processing Engine for SeizeIT2.

Processes genuine physiological signals belonging to the same participant:
  - ECG: R-peak detection, instantaneous heart rate (BPM), baseline vs ictal HR ratio, tachycardia detection.
  - EMG: Muscle tone envelope, RMS activation energy, motor burst detection.
  - MOV: 3D accelerometer magnitude, motion intensity index, kinetic surge detection.

All calculations are mathematically genuine and derived directly from the participant's own EDF files.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import mne
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

import config


def _bandpass(signal: np.ndarray, low: float, high: float, fs: float, order: int = 3) -> np.ndarray:
    nyq = 0.5 * fs
    low_n = max(low / nyq, 1e-4)
    high_n = min(high / nyq, 0.999)
    b, a = butter(order, [low_n, high_n], btype="band")
    return filtfilt(b, a, signal)


def analyze_ecg(ecg_signal: np.ndarray, fs: float = config.SAMPLING_RATE,
                window_span: tuple[float, float] | None = None,
                baseline_span: tuple[float, float] | None = None) -> dict[str, Any]:
    """
    Extract R-peaks and compute real heart rate metrics from raw ECG.
    """
    signal = np.asarray(ecg_signal, dtype=np.float64).squeeze()
    if signal.ndim > 1:
        signal = signal[0]
    if signal.size < int(fs * 2):
        return {
            "available": False,
            "reason": "Insufficient ECG signal duration for analysis."
        }

    # Bandpass filter for QRS enhancement (5-25 Hz)
    filtered = _bandpass(signal, 5.0, 25.0, fs)
    diff = np.diff(filtered)
    squared = diff ** 2

    # Moving average integrator (~150ms window)
    int_window = int(0.15 * fs)
    integrated = np.convolve(squared, np.ones(int_window) / int_window, mode="same")

    # Dynamic peak detection
    threshold = np.mean(integrated) + 0.8 * np.std(integrated)
    min_dist = int(0.35 * fs)  # Max ~170 bpm refractory
    peaks, _ = find_peaks(integrated, height=threshold, distance=min_dist)

    if len(peaks) < 2:
        return {
            "available": False,
            "reason": "No reliable QRS complexes detected in ECG signal."
        }

    # Instantaneous BPM from RR intervals
    rr_sec = np.diff(peaks) / fs
    valid_rr = rr_sec[(rr_sec >= 0.3) & (rr_sec <= 2.0)]
    if len(valid_rr) == 0:
        return {"available": False, "reason": "Unstable ECG rhythm."}

    bpm_series = 60.0 / valid_rr
    median_bpm = float(np.median(bpm_series))
    mean_bpm = float(np.mean(bpm_series))
    min_bpm = float(np.min(bpm_series))
    max_bpm = float(np.max(bpm_series))

    # Evaluate window vs baseline if spans provided
    window_bpm = None
    baseline_bpm = None
    hr_ratio = None
    tachycardia = False

    peak_times = peaks / fs
    if window_span is not None:
        w_start, w_end = window_span
        w_mask = (peak_times[1:] >= w_start) & (peak_times[1:] <= w_end)
        w_rr = rr_sec[w_mask]
        if len(w_rr) > 0:
            window_bpm = float(np.median(60.0 / w_rr[(w_rr >= 0.3) & (w_rr <= 2.0)])) if np.any((w_rr >= 0.3) & (w_rr <= 2.0)) else None

    if baseline_span is not None:
        b_start, b_end = baseline_span
        b_mask = (peak_times[1:] >= b_start) & (peak_times[1:] <= b_end)
        b_rr = rr_sec[b_mask]
        if len(b_rr) > 0:
            baseline_bpm = float(np.median(60.0 / b_rr[(b_rr >= 0.3) & (b_rr <= 2.0)])) if np.any((b_rr >= 0.3) & (b_rr <= 2.0)) else None

    if window_bpm is not None and baseline_bpm is not None and baseline_bpm > 20:
        hr_ratio = round(float(window_bpm / baseline_bpm), 3)
        tachycardia = bool(hr_ratio >= 1.15)
    elif median_bpm > 0:
        window_bpm = median_bpm

    return {
        "available": True,
        "median_bpm": round(median_bpm, 1),
        "mean_bpm": round(mean_bpm, 1),
        "min_bpm": round(min_bpm, 1),
        "max_bpm": round(max_bpm, 1),
        "window_bpm": round(window_bpm, 1) if window_bpm else None,
        "baseline_bpm": round(baseline_bpm, 1) if baseline_bpm else None,
        "ratio": hr_ratio,
        "tachycardia": tachycardia,
        "qrs_count": len(peaks),
    }


def analyze_emg(emg_signal: np.ndarray, fs: float = config.SAMPLING_RATE,
                window_span: tuple[float, float] | None = None,
                baseline_span: tuple[float, float] | None = None) -> dict[str, Any]:
    """
    Extract muscle tone and activation bursts from raw EMG.
    """
    signal = np.asarray(emg_signal, dtype=np.float64).squeeze()
    if signal.ndim > 1:
        signal = signal[0]
    if signal.size < int(fs * 2):
        return {"available": False, "reason": "Insufficient EMG signal duration."}

    # High-pass filter above 15 Hz to remove motion artifacts, then rectify
    filtered = _bandpass(signal, 15.0, min(100.0, 0.45 * fs), fs)
    rectified = np.abs(filtered)
    env_window = int(0.2 * fs)
    envelope = np.convolve(rectified, np.ones(env_window) / env_window, mode="same")

    mean_env = float(np.mean(envelope))
    rms = float(np.sqrt(np.mean(signal ** 2)))

    window_rms = None
    baseline_rms = None
    burst_ratio = None
    active_motor = False

    time_vec = np.arange(len(signal)) / fs
    if window_span is not None:
        w_start, w_end = window_span
        w_mask = (time_vec >= w_start) & (time_vec <= w_end)
        if np.any(w_mask):
            window_rms = float(np.sqrt(np.mean(signal[w_mask] ** 2)))

    if baseline_span is not None:
        b_start, b_end = baseline_span
        b_mask = (time_vec >= b_start) & (time_vec <= b_end)
        if np.any(b_mask):
            baseline_rms = float(np.sqrt(np.mean(signal[b_mask] ** 2)))

    if window_rms is not None and baseline_rms is not None and baseline_rms > 1e-9:
        burst_ratio = round(float(window_rms / baseline_rms), 3)
        active_motor = bool(burst_ratio >= 1.5)

    return {
        "available": True,
        "mean_envelope": round(mean_env, 2),
        "rms_amplitude": round(rms, 2),
        "window_rms": round(window_rms, 2) if window_rms else None,
        "baseline_rms": round(baseline_rms, 2) if baseline_rms else None,
        "burst_ratio": burst_ratio,
        "motor_activation": active_motor,
    }


def analyze_movement(mov_signal: np.ndarray, fs: float = config.MOV_SAMPLING_RATE,
                     window_span: tuple[float, float] | None = None,
                     baseline_span: tuple[float, float] | None = None) -> dict[str, Any]:
    """
    Extract kinetic index and motion surge from 3-axis / multi-axis accelerometry.
    """
    signal = np.asarray(mov_signal, dtype=np.float64)
    if signal.ndim == 1:
        signal = signal.reshape(1, -1)
    if signal.shape[1] < int(fs * 2):
        return {"available": False, "reason": "Insufficient movement signal duration."}

    # If multi-channel accelerometer, take Euclidean 3D norm of first 3 channels (X, Y, Z)
    if signal.shape[0] >= 3:
        acc_mag = np.sqrt(signal[0] ** 2 + signal[1] ** 2 + signal[2] ** 2)
    else:
        acc_mag = np.abs(signal[0])

    motion_var = float(np.var(acc_mag))
    mean_motion = float(np.mean(acc_mag))

    window_mag = None
    baseline_mag = None
    surge_ratio = None
    hyperkinetic = False

    time_vec = np.arange(len(acc_mag)) / fs
    if window_span is not None:
        w_start, w_end = window_span
        w_mask = (time_vec >= w_start) & (time_vec <= w_end)
        if np.any(w_mask):
            window_mag = float(np.std(acc_mag[w_mask]))

    if baseline_span is not None:
        b_start, b_end = baseline_span
        b_mask = (time_vec >= b_start) & (time_vec <= b_end)
        if np.any(b_mask):
            baseline_mag = float(np.std(acc_mag[b_mask]))

    if window_mag is not None and baseline_mag is not None and baseline_mag > 1e-9:
        surge_ratio = round(float(window_mag / baseline_mag), 3)
        hyperkinetic = bool(surge_ratio >= 2.0)

    return {
        "available": True,
        "mean_acceleration": round(mean_motion, 2),
        "motion_variance": round(motion_var, 4),
        "window_motion_std": round(window_mag, 3) if window_mag else None,
        "baseline_motion_std": round(baseline_mag, 3) if baseline_mag else None,
        "surge_ratio": surge_ratio,
        "hyperkinetic": hyperkinetic,
    }


def load_and_process_multimodal_recording(
        subject_id: str, run_idx: int,
        window_span: tuple[float, float] | None = None,
        baseline_span: tuple[float, float] | None = None
) -> dict[str, Any]:
    """
    Read genuine EDF recordings for one subject run across all available modalities.
    """
    session_dir = Path(config.SEIZEIT2_DIR) / subject_id / "ses-01"
    run_str = f"run-{run_idx:02d}"

    out: dict[str, Any] = {
        "subject_id": subject_id,
        "run": run_idx,
        "vitals": {"available": False},
        "emg": {"available": False},
        "movement": {"available": False},
    }

    # 1. ECG
    ecg_path = session_dir / "ecg" / f"{subject_id}_ses-01_task-szMonitoring_{run_str}_ecg.edf"
    if ecg_path.is_file() and ecg_path.stat().st_size > 1024:
        try:
            raw_ecg = mne.io.read_raw_edf(str(ecg_path), preload=True, verbose="ERROR")
            sfreq = float(raw_ecg.info["sfreq"])
            data_ecg = raw_ecg.get_data()
            max_s = int(round(120 * sfreq))
            if data_ecg.shape[-1] > max_s:
                data_ecg = data_ecg[:, :max_s]
            out["vitals"] = analyze_ecg(data_ecg, fs=sfreq, window_span=window_span, baseline_span=baseline_span)
        except Exception as exc:
            out["vitals"] = {"available": False, "reason": str(exc)}

    # 2. EMG
    emg_path = session_dir / "emg" / f"{subject_id}_ses-01_task-szMonitoring_{run_str}_emg.edf"
    if emg_path.is_file() and emg_path.stat().st_size > 1024:
        try:
            raw_emg = mne.io.read_raw_edf(str(emg_path), preload=True, verbose="ERROR")
            sfreq = float(raw_emg.info["sfreq"])
            data_emg = raw_emg.get_data()
            max_s = int(round(120 * sfreq))
            if data_emg.shape[-1] > max_s:
                data_emg = data_emg[:, :max_s]
            out["emg"] = analyze_emg(data_emg, fs=sfreq, window_span=window_span, baseline_span=baseline_span)
        except Exception as exc:
            out["emg"] = {"available": False, "reason": str(exc)}

    # 3. MOV
    mov_path = session_dir / "mov" / f"{subject_id}_ses-01_task-szMonitoring_{run_str}_mov.edf"
    if mov_path.is_file() and mov_path.stat().st_size > 1024:
        try:
            raw_mov = mne.io.read_raw_edf(str(mov_path), preload=True, verbose="ERROR")
            sfreq = float(raw_mov.info["sfreq"])
            data_mov = raw_mov.get_data()
            max_s = int(round(120 * sfreq))
            if data_mov.shape[-1] > max_s:
                data_mov = data_mov[:, :max_s]
            out["movement"] = analyze_movement(data_mov, fs=sfreq, window_span=window_span, baseline_span=baseline_span)
        except Exception as exc:
            out["movement"] = {"available": False, "reason": str(exc)}

    return out
