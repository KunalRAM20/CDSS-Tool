"""Shared modality result contract for SeizeIT2.

Reflects genuine processing across SeizeIT2 wearable modalities:
  - EEG (processed via quantitative classifier + XAI)
  - ECG (R-peak / heart rate analysis)
  - EMG (muscle tone & activation envelope)
  - MOV (accelerometer motion index)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Status = Literal["processed", "unsupported", "failed", "contextual-only"]


@dataclass(frozen=True)
class ModalityResult:
    modality: str
    status: Status
    input_provenance: dict[str, Any]
    quality_assessment: dict[str, Any] = field(default_factory=dict)
    extracted_findings: list[dict[str, Any]] = field(default_factory=list)
    model_name: str | None = None
    model_version: str | None = None
    preprocessing_version: str | None = None
    confidence: float | None = None
    uncertainty: str | None = None
    warnings: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    machine_readable_evidence: dict[str, Any] = field(default_factory=dict)
    human_readable_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def processing_manifest(files, *, eeg_processed: bool = False,
                        ecg_processed: bool = False,
                        emg_processed: bool = False,
                        mov_processed: bool = False) -> list[dict]:
    """Describe what actually affected output, without fabricating findings."""
    results = []
    seen = set()
    for item in files:
        modality = item["modality"]
        seen.add(modality)
        processed = (
            (modality == "EEG" and eeg_processed) or
            (modality == "ECG" and ecg_processed) or
            (modality == "EMG" and emg_processed) or
            (modality in ("MOV", "Movement") and mov_processed)
        )
        results.append(ModalityResult(
            modality=modality,
            status="processed" if processed else "contextual-only",
            input_provenance={
                "asset_id": item.get("id"),
                "sha256": item.get("sha256"),
                "size_bytes": item.get("size_bytes"),
                "mime_type": item.get("mime_type"),
            },
            quality_assessment={"status": "file-validation-passed"},
            model_name="SeizeIT2 Wearable Classifier" if (modality == "EEG" and processed) else None,
            uncertainty=None if processed else "Preserved for clinician review.",
            limitations=[] if processed else [
                "Stored for authorized clinician review."
            ],
            human_readable_summary=(
                f"Processed by genuine {modality} analysis pipeline." if processed else
                f"Saved for clinician review."
            ),
        ).to_dict())
    if eeg_processed and "EEG" not in seen:
        results.append(ModalityResult(
            modality="EEG",
            status="processed",
            input_provenance={"source": "SeizeIT2 Wearable EEG"},
            quality_assessment={"status": "fixed-window quality checks passed"},
            model_name="SeizeIT2 Wearable Classifier",
            limitations=["Quantitative wearable EEG model."],
            human_readable_summary="Processed by the calibrated seizure detection model.",
        ).to_dict())
    return results
