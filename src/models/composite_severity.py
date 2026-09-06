"""
Transparent Multimodal Severity and Clinical Corroboration Grading (Level 1 -> Level 5).

This module computes an additive, auditable corroboration score over genuine
SeizeIT2 multimodal measurements belonging to the same participant:
  1. EEG Evidence Tier: derived from the calibrated seizure detection model.
  2. ECG Heart-Rate Response: measured from the participant's own ECG (R-peak analysis).
  3. Seizure Burden: calculated from the participant's monitoring records.
  4. Impaired Awareness: extracted from the BIDS event semiology annotation (_ia_).
  5. Motor / Kinetic Semiology: extracted from the BIDS event semiology annotation (_m_).

Every term is reported with its exact weight, measurement, and clinical rationale.
There are NO fabricated donor matchings or synthetic imaging inputs.
"""
from __future__ import annotations

from typing import Any
import config

HEART_RATE_BANDS = (
    (1.30, 1.00, "marked ictal tachycardia"),
    (1.20, 0.70, "moderate ictal tachycardia"),
    (1.10, 0.40, "mild ictal heart-rate rise"),
)

BURDEN_BANDS = (
    (2.00, 1.00, "high recorded seizure frequency"),
    (0.50, 0.60, "moderate recorded seizure frequency"),
    (0.01, 0.30, "low but non-zero recorded seizure frequency"),
)


def _term(name: str, label: str, points: float, weight: float,
          detail: str, *, available: bool = True,
          measurement=None) -> dict[str, Any]:
    return {
        "name": name,
        "label": label,
        "points": round(float(points), 3),
        "max_points": round(float(weight), 3),
        "detail": detail,
        "available": bool(available),
        "measurement": measurement,
    }


def _eeg_term(eeg_level: int | None) -> dict[str, Any]:
    weight = config.MULTIMODAL_SEVERITY_WEIGHTS["eeg_evidence"]
    if eeg_level is None:
        return _term("eeg_evidence", "EEG Evidence Tier", 0.0, weight,
                     "No EEG evidence tier was produced for this window.",
                     available=False)
    level = int(eeg_level)
    points = (level - 1) * (weight / 4.0)
    return _term(
        "eeg_evidence", "EEG Evidence Tier", points, weight,
        f"EEG evidence Level {level} of 5 contributes {points:.2f} points.",
        measurement=f"Level {level}")


def _heart_rate_term(vitals: dict[str, Any], is_seizure: bool = True) -> dict[str, Any]:
    weight = config.MULTIMODAL_SEVERITY_WEIGHTS["ictal_heart_rate"]
    if not vitals or not vitals.get("available"):
        return _term(
            "ictal_heart_rate", "Ictal Heart-Rate Elevation", 0.0, weight,
            vitals.get("reason", "No ECG recording was available.") if vitals else "No ECG recording was available.",
            available=False)

    ratio = vitals.get("ratio")
    baseline = vitals.get("baseline_bpm")
    window = vitals.get("window_bpm")
    median_hr = vitals.get("median_bpm")

    if ratio is not None:
        measurement = (f"{baseline:.0f} -> {window:.0f} bpm (x{ratio:.2f})"
                       if baseline and window else f"x{ratio:.2f}")
    elif median_hr is not None:
        measurement = f"{median_hr:.0f} bpm"
        ratio = 1.0
    else:
        measurement = "N/A"
        ratio = 1.0

    if not is_seizure:
        return _term(
            "ictal_heart_rate", "Heart Rate (Background)",
            0.0, weight,
            f"Measured {measurement} during non-ictal background; scored zero.",
            measurement=measurement)

    for threshold, fraction, description in HEART_RATE_BANDS:
        if ratio >= threshold:
            return _term("ictal_heart_rate", "Ictal Heart-Rate Elevation",
                         weight * fraction, weight,
                         f"{description}: measured {measurement} from participant's ECG.",
                         measurement=measurement)

    return _term("ictal_heart_rate", "Ictal Heart-Rate Elevation", 0.0, weight,
                 f"No significant heart-rate elevation: measured {measurement}.",
                 measurement=measurement)


def _burden_term(profile: dict[str, Any]) -> dict[str, Any]:
    weight = config.MULTIMODAL_SEVERITY_WEIGHTS["seizure_burden"]
    if not profile:
        return _term("seizure_burden", "Recorded Seizure Burden", 0.0, weight,
                     "Monitoring seizure count was not recorded.",
                     available=False)
    per_day = float(profile.get("seizures_per_24h", 0.0))
    count = int(profile.get("seizure_count", 0))
    hours = float(profile.get("monitored_hours", 0.0))
    measurement = f"{count} seizure(s) in {hours:.1f} h ({per_day:.2f}/24 h)"

    for threshold, fraction, description in BURDEN_BANDS:
        if per_day >= threshold:
            return _term("seizure_burden", "Recorded Seizure Burden",
                         weight * fraction, weight,
                         f"{description}: {measurement}.",
                         measurement=measurement)

    return _term("seizure_burden", "Recorded Seizure Burden", 0.0, weight,
                 f"Low/zero recorded baseline burden ({measurement}).",
                 measurement=measurement)


def _awareness_term(event_semiology: dict[str, Any] | None) -> dict[str, Any]:
    weight = config.MULTIMODAL_SEVERITY_WEIGHTS["impaired_awareness"]
    if not event_semiology:
        return _term("impaired_awareness", "Impaired Awareness", 0.0, weight,
                     "Background window or awareness state unrecorded.",
                     measurement="retained/NA")

    event_type = event_semiology.get("event_type", "")
    impaired = "_ia_" in event_type or event_semiology.get("impaired_awareness", False)
    if impaired:
        return _term("impaired_awareness", "Impaired Awareness", weight, weight,
                     f"SeizeIT2 annotation records impaired awareness ({event_type}).",
                     measurement="impaired")
    return _term("impaired_awareness", "Impaired Awareness", 0.0, weight,
                 f"Awareness retained or focal aware ({event_type}).",
                 measurement="retained")


def _motor_term(event_semiology: dict[str, Any] | None,
                emg_data: dict[str, Any] | None = None,
                mov_data: dict[str, Any] | None = None) -> dict[str, Any]:
    weight = config.MULTIMODAL_SEVERITY_WEIGHTS["motor_semiology"]
    if not event_semiology and not (emg_data and emg_data.get("motor_activation")) and not (mov_data and mov_data.get("hyperkinetic")):
        return _term("motor_semiology", "Motor Semiology & Activity", 0.0, weight,
                     "No motor activity or non-motor background.",
                     measurement="non-motor")

    event_type = (event_semiology or {}).get("event_type", "")
    is_motor = "_m_" in event_type or "tonic" in event_type or "hyperkinetic" in event_type or "automatisms" in event_type
    emg_active = bool(emg_data and emg_data.get("motor_activation"))
    mov_active = bool(mov_data and mov_data.get("hyperkinetic"))

    if is_motor or emg_active or mov_active:
        detail_reasons = []
        if is_motor:
            detail_reasons.append(f"annotated {event_type}")
        if emg_active:
            detail_reasons.append("EMG burst activation")
        if mov_active:
            detail_reasons.append("accelerometer kinetic surge")
        return _term("motor_semiology", "Motor Semiology & Activity", weight, weight,
                     f"Motor semiology detected: {', '.join(detail_reasons)}.",
                     measurement="motor/kinetic")

    return _term("motor_semiology", "Motor Semiology & Activity", 0.0, weight,
                 f"Non-motor event ({event_type}).",
                 measurement="non-motor")


def compute_multimodal_severity(*, eeg_level: int | None,
                                vitals: dict[str, Any] | None = None,
                                emg: dict[str, Any] | None = None,
                                movement: dict[str, Any] | None = None,
                                profile: dict[str, Any] | None = None,
                                semiology: dict[str, Any] | None = None,
                                is_seizure: bool = True) -> dict[str, Any]:
    """
    Compute transparent multimodal corroboration grade from genuine participant data.
    """
    terms = [
        _eeg_term(eeg_level),
        _heart_rate_term(vitals or {}, is_seizure=is_seizure),
        _burden_term(profile or {}),
        _awareness_term(semiology),
        _motor_term(semiology, emg_data=emg, mov_data=movement),
    ]

    total = sum(term["points"] for term in terms)
    attainable = sum(term["max_points"] for term in terms)
    available_max = sum(term["max_points"] for term in terms if term["available"])
    missing = [term["label"] for term in terms if not term["available"]]

    level = 5
    for index, bound in enumerate(config.MULTIMODAL_SEVERITY_THRESHOLDS, start=1):
        if total <= bound:
            level = index
            break

    return {
        "level": int(level),
        "label": config.SEVERITY_LEVELS[level],
        "score": round(float(total), 3),
        "max_score": round(float(attainable), 3),
        "available_max_score": round(float(available_max), 3),
        "terms": terms,
        "missing_inputs": missing,
        "thresholds": list(config.MULTIMODAL_SEVERITY_THRESHOLDS),
        "grading_basis": "additive multimodal sensor & semiology corroboration",
        "caveat": (
            "Multimodal severity is an auditable rule-based summary over genuine "
            "participant sensor tracks and clinical annotations. It provides decision "
            "support and is not an autonomous clinical prescription."
        ),
    }


def compute_composite_severity(*args, **kwargs):
    """Compatibility alias for multimodal severity."""
    # Map kwargs if older caller used donor/anchor parameters
    eeg_level = kwargs.get("eeg_level")
    vitals = kwargs.get("vitals")
    profile = kwargs.get("profile")
    anchor = kwargs.get("anchor")
    semiology = None
    is_seizure = True
    if anchor is not None:
        if hasattr(anchor, "event_type"):
            semiology = {
                "event_type": anchor.event_type,
                "impaired_awareness": getattr(anchor, "impaired_awareness", False),
                "motor": getattr(anchor, "motor", False),
            }
            is_seizure = getattr(anchor, "is_seizure", True)
        elif isinstance(anchor, dict):
            semiology = anchor
            is_seizure = anchor.get("kind") == "seizure"

    return compute_multimodal_severity(
        eeg_level=eeg_level,
        vitals=vitals,
        profile=profile,
        semiology=semiology,
        is_seizure=is_seizure
    )
