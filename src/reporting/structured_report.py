"""One structured fact source for approved JSON and PDF exports in SeizeIT2."""
from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from typing import Any

import config
from src.processing import processing_manifest

DISCLAIMER = (
    "Clinical decision support for qualified healthcare professionals. This research "
    "model and automated analysis is not a standalone diagnosis, treatment plan, "
    "or substitute for clinician judgement."
)


def _field(bundle: Any, key: str, default=None):
    """Read one column from a sqlite3.Row or a plain dict."""
    try:
        value = bundle[key]
    except (KeyError, IndexError, TypeError):
        return default
    return default if value is None else value


def build_report_schema(bundle: Any, validation: Any, files: list[dict]) -> dict[str, Any]:
    if validation is None or _field(validation, "decision") not in {"approve", "modify", "reject"}:
        raise ValueError("A doctor-approved or doctor-reviewed report is required for final export.")

    reviewed = _field(validation, "edited_content") or _field(bundle, "content", "")
    try:
        xai_payload = json.loads(_field(bundle, "xai_json") or "{}")
        if not isinstance(xai_payload, dict):
            xai_payload = {}
    except (TypeError, ValueError, json.JSONDecodeError):
        xai_payload = {}

    try:
        modality = json.loads(_field(bundle, "modality_json") or "{}")
        if not isinstance(modality, dict):
            modality = {}
    except (TypeError, ValueError, json.JSONDecodeError):
        modality = {}

    windows = xai_payload.get("window_analysis", [])
    if not isinstance(windows, list):
        windows = []
    events = xai_payload.get("candidate_events", [])
    if not isinstance(events, list):
        events = []

    multimodal_severity = xai_payload.get("composite_severity")
    vitals = modality.get("vitals") or {}
    emg_data = modality.get("emg") or {}
    mov_data = modality.get("movement") or {}
    rec_meta = modality.get("recording_metadata") or {}

    limitations = [
        "Analyzed using the calibrated SeizeIT2 wearable EEG seizure detection model.",
        "Corroborating physiological data (ECG, EMG, MOV) is linked from the participant's recording session.",
        "The 5-level grade is a calibrated probability and multimodal evidence tier, requiring qualified physician review.",
    ]

    schema = {
        "schema": {"name": "epilepsy-cdss-seizeit2-report", "version": "2.0"},
        "report": {
            "reference_id": f"report-{_field(bundle, 'report_id', 0)}",
            "status": _field(validation, "decision", "draft"),
            "version": int(_field(validation, "id", 1)),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "ai_draft_preserved": True,
        },
        "case": {
            "record_type": "seizeit2-clinical-record",
            "internal_patient_id": str(_field(bundle, "patient_id", 0)),
            "patient_name": _field(bundle, "name", "N/A"),
            "biological_sex": _field(bundle, "sex", "Not specified"),
            "age": _field(bundle, "age"),
            "dataset_source": "SeizeIT2 (OpenNeuro ds005873)",
            "created_at": _field(bundle, "patient_created_at") or _field(bundle, "created_at"),
            "recording_metadata": {
                "sampling_rate_hz": rec_meta.get("sampling_rate", config.SAMPLING_RATE),
                "duration_seconds": rec_meta.get("duration_seconds", 0.0),
                "channel_names": rec_meta.get("channel_names", ["EEG 1"]),
            },
        },
        "analysis": {
            "question": "Does this EEG segment contain quantitative evidence consistent with an epileptic seizure?",
            "model_name": _field(bundle, "model_name", "SeizeIT2 Calibrated Classifier"),
            "seizure_class_probability": _field(bundle, "seizure_prob", 0.0),
            "model_evidence_level": {
                "level": _field(bundle, "severity_level", 1),
                "label": _field(bundle, "severity_label", "Very Low"),
                "basis": _field(bundle, "severity_method", "calibrated seizure-probability band"),
            },
            "windows_analyzed": len(windows),
            "window_level_analysis": windows,
            "candidate_model_evidence_events": events,
            "xai_top_features": xai_payload.get("top_features", []),
        },
        "multimodal_corroboration": {
            "vitals": vitals,
            "emg": emg_data,
            "movement": mov_data,
            "corroboration_tier": multimodal_severity,
        },
        "doctor_review": {
            "doctor_name": _field(validation, "doctor_name", "Pending Doctor Review"),
            "decision": _field(validation, "decision", "pending"),
            "reviewed_content": reviewed,
            "notes": _field(validation, "notes", ""),
            "reviewed_at": _field(validation, "validated_at", ""),
        },
        "limitations": limitations,
        "disclaimer": DISCLAIMER,
    }

    return schema


def validate_report_consistency(report: dict) -> bool:
    """Pre-generation report validation."""
    analysis = report.get("analysis", {})
    prob_val = float(analysis.get("seizure_class_probability", 0.0) or 0.0)
    return 0.0 <= prob_val <= 1.0


def as_json_bytes(report: dict) -> bytes:
    validate_report_consistency(report)
    return json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8")


def as_pdf_bytes(report: dict) -> bytes:
    """Create a publication-grade, professional clinical PDF report."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
            KeepTogether, PageBreak
        )
        from reportlab.pdfgen import canvas
        import os

        class NumberedCanvas(canvas.Canvas):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._saved_page_states = []

            def showPage(self):
                self._saved_page_states.append(dict(self.__dict__))
                self._startPage()

            def save(self):
                num_pages = len(self._saved_page_states)
                for state in self._saved_page_states:
                    self.__dict__.update(state)
                    self.draw_page_decorations(num_pages)
                    super().showPage()
                super().save()

            def draw_page_decorations(self, page_count):
                self.saveState()
                self.setFont("Helvetica", 8)
                self.setFillColor(colors.HexColor("#64748B"))

                # Running Header (Pages 2+)
                if self._pageNumber > 1:
                    ref_id = report.get("report", {}).get("reference_id", "N/A")
                    self.drawString(36, 762, f"SeizeIT2 Clinical Decision Support Report  |  Ref: #{ref_id}")
                    self.drawRightString(576, 762, "CONFIDENTIAL CLINICAL RECORD")
                    self.setStrokeColor(colors.HexColor("#CBD5E1"))
                    self.setLineWidth(0.5)
                    self.line(36, 755, 576, 755)

                # Running Footer (All Pages)
                self.setStrokeColor(colors.HexColor("#CBD5E1"))
                self.setLineWidth(0.5)
                self.line(36, 36, 576, 36)
                self.drawString(36, 24, "CONFIDENTIAL — MEDICAL DECISION SUPPORT ONLY — NOT AN AUTONOMOUS DIAGNOSIS")
                page_text = f"Page {self._pageNumber} of {page_count}"
                self.drawRightString(576, 24, page_text)
                self.restoreState()

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            leftMargin=36,
            rightMargin=36,
            topMargin=40,
            bottomMargin=40,
            pageCompression=0
        )

        styles = getSampleStyleSheet()

        header_title_style = ParagraphStyle(
            'HeaderTitle', parent=styles['Heading1'],
            fontName='Helvetica-Bold', fontSize=13, leading=16,
            textColor=colors.HexColor('#FFFFFF'), spaceAfter=2)
        header_sub_style = ParagraphStyle(
            'HeaderSub', parent=styles['Normal'],
            fontName='Helvetica', fontSize=7.5, leading=9.5,
            textColor=colors.HexColor('#94A3B8'))
        header_meta_style = ParagraphStyle(
            'HeaderMeta', parent=styles['Normal'],
            fontName='Helvetica', fontSize=7.5, leading=10,
            alignment=2, textColor=colors.HexColor('#F8FAFC'))
        section_heading_style = ParagraphStyle(
            'SectionHeading', parent=styles['Heading2'],
            fontName='Helvetica-Bold', fontSize=9.5, leading=12,
            textColor=colors.HexColor('#0F172A'), spaceBefore=8, spaceAfter=2)
        sub_heading_style = ParagraphStyle(
            'SubHeading', parent=styles['Heading3'],
            fontName='Helvetica-Bold', fontSize=8, leading=10,
            textColor=colors.HexColor('#1E293B'), spaceBefore=4, spaceAfter=2)
        label_style = ParagraphStyle(
            'FieldLabel', parent=styles['Normal'],
            fontName='Helvetica-Bold', fontSize=7.5, leading=9.5,
            textColor=colors.HexColor('#64748B'))
        value_style = ParagraphStyle(
            'FieldValue', parent=styles['Normal'],
            fontName='Helvetica', fontSize=7.5, leading=9.5,
            textColor=colors.HexColor('#0F172A'))
        body_style = ParagraphStyle(
            'BodyTextCustom', parent=styles['Normal'],
            fontName='Helvetica', fontSize=7.5, leading=10,
            textColor=colors.HexColor('#334155'))
        table_cell_bold = ParagraphStyle(
            'TableCellBold', parent=styles['Normal'],
            fontName='Helvetica-Bold', fontSize=7.5, leading=9.5,
            textColor=colors.HexColor('#0F172A'))
        table_cell_text = ParagraphStyle(
            'TableCellText', parent=styles['Normal'],
            fontName='Helvetica', fontSize=7, leading=9,
            textColor=colors.HexColor('#334155'))
        disclaimer_style = ParagraphStyle(
            'DisclaimerText', parent=styles['Normal'],
            fontName='Helvetica', fontSize=6.5, leading=8.5,
            textColor=colors.HexColor('#64748B'))

        elements = []

        rep_meta = report.get('report', {})
        case = report.get('case', {})
        doc_rev = report.get('doctor_review', {})
        analysis = report.get('analysis', {})
        multimodal = report.get('multimodal_corroboration', {})
        vitals = multimodal.get('vitals', {})
        emg = multimodal.get('emg', {})
        mov = multimodal.get('movement', {})
        corrob_tier = multimodal.get('corroboration_tier') or {}

        ref_id = rep_meta.get('reference_id', 'N/A')
        gen_date = str(case.get('created_at') or rep_meta.get('generated_at', ''))[:10]
        pat_id = case.get('internal_patient_id', 'N/A')
        pat_name = case.get('patient_name', 'N/A')
        sex = case.get('biological_sex') or 'Not specified'
        rec_meta = case.get('recording_metadata', {})

        doc_name = doc_rev.get('doctor_name', 'Pending Doctor Review')
        decision = str(doc_rev.get('decision', 'pending')).lower()
        reviewed_at = str(doc_rev.get('reviewed_at', ''))[:16] or gen_date

        prob_val = float(analysis.get('seizure_class_probability', 0.0) or 0.0)
        prob_pct = prob_val * 100.0 if prob_val <= 1.0 else prob_val
        is_seizure = prob_val >= float(analysis.get("decision_threshold", 0.20))
        evidence_dict = analysis.get('model_evidence_level', {})
        eeg_lvl = int(evidence_dict.get('level', 1))
        eeg_label = str(evidence_dict.get('label', f'Level {eeg_lvl}'))

        if decision in ['approve', 'approved']:
            status_badge = "<font color='#16A34A'><b>[ APPROVED ]</b></font>"
        elif decision in ['modify', 'modified']:
            status_badge = "<font color='#D97706'><b>[ MODIFIED ]</b></font>"
        elif decision in ['reject', 'rejected']:
            status_badge = "<font color='#DC2626'><b>[ REJECTED ]</b></font>"
        else:
            status_badge = "<font color='#2563EB'><b>[ DRAFT / PENDING ]</b></font>"

        # Banner
        banner_data = [
            [
                Paragraph("<b>SEIZEIT2 CLINICAL DECISION-SUPPORT REPORT</b>", header_title_style),
                Paragraph(f"<b>Report Ref:</b> #{ref_id}<br/><b>Generated:</b> {gen_date}", header_meta_style)
            ],
            [
                Paragraph("Wearable Quantitative EEG & Multimodal Biomarker Analysis · OpenNeuro ds005873", header_sub_style),
                Paragraph(f"<b>Sign-Off Status:</b> {status_badge}", header_meta_style)
            ]
        ]
        banner_table = Table(banner_data, colWidths=[360, 180])
        banner_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#0F172A')),
            ('PADDING', (0,0), (-1,-1), 6),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        elements.append(banner_table)
        elements.append(Spacer(1, 6))

        # Metadata Strip
        meta_strip_data = [
            [
                Paragraph("<b>Participant:</b>", label_style),
                Paragraph(f"<b>{pat_name}</b>", value_style),
                Paragraph("<b>Participant ID:</b>", label_style),
                Paragraph(f"#P-{pat_id}", value_style),
                Paragraph("<b>Reviewing Doctor:</b>", label_style),
                Paragraph(f"<b>{doc_name}</b>", value_style),
            ],
            [
                Paragraph("<b>Biological Sex:</b>", label_style),
                Paragraph(f"{sex}", value_style),
                Paragraph("<b>Sampling Rate:</b>", label_style),
                Paragraph(f"{rec_meta.get('sampling_rate_hz', 256.0)} Hz", value_style),
                Paragraph("<b>Review Date:</b>", label_style),
                Paragraph(f"{reviewed_at}", value_style),
            ]
        ]
        meta_strip_table = Table(meta_strip_data, colWidths=[75, 115, 75, 85, 90, 100])
        meta_strip_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F8FAFC')),
            ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#CBD5E1')),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
            ('PADDING', (0,0), (-1,-1), 4),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        elements.append(meta_strip_table)
        elements.append(Spacer(1, 6))

        # 1. Quantitative EEG Analysis
        elements.append(Paragraph("1. Quantitative EEG Seizure Detection & Evidence Tier", section_heading_style))
        elements.append(HRFlowable(width="100%", thickness=0.75, color=colors.HexColor('#CBD5E1'), spaceBefore=0, spaceAfter=4))

        eeg_box_data = [
            [
                Paragraph(f"<b>Model:</b> {analysis.get('model_name', 'SeizeIT2 Calibrated Classifier')}", table_cell_text),
                Paragraph(f"<b>Calibrated Seizure Probability:</b> <font size=10 color='{'#DC2626' if is_seizure else '#16A34A'}'><b>{prob_pct:.1f}%</b></font>", table_cell_text),
            ],
            [
                Paragraph(f"<b>Classification:</b> <font color='{'#DC2626' if is_seizure else '#16A34A'}'><b>{'Ictal Seizure Activity' if is_seizure else 'Non-Ictal Background'}</b></font>", table_cell_text),
                Paragraph(f"<b>EEG Evidence Tier:</b> <font size=9 color='{'#DC2626' if eeg_lvl >= 4 else ('#D97706' if eeg_lvl == 3 else '#16A34A')}'><b>Level {eeg_lvl} ({eeg_label})</b></font>", table_cell_text),
            ]
        ]
        eeg_box_table = Table(eeg_box_data, colWidths=[270, 270])
        eeg_box_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F1F5F9')),
            ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#CBD5E1')),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
            ('PADDING', (0,0), (-1,-1), 5),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        elements.append(eeg_box_table)
        elements.append(Spacer(1, 6))

        # 2. Multimodal Sensor Corroboration
        elements.append(Paragraph("2. Multimodal Sensor & Clinical Semiology Corroboration", section_heading_style))
        elements.append(HRFlowable(width="100%", thickness=0.75, color=colors.HexColor('#CBD5E1'), spaceBefore=0, spaceAfter=4))

        hr_str = f"{vitals.get('median_bpm', 'N/A')} bpm" if vitals.get("available") else "Unrecorded"
        if vitals.get("ratio"):
            hr_str += f" (ictal surge x{vitals['ratio']:.2f})"
        emg_str = f"Burst ratio {emg.get('burst_ratio', 'N/A')} (RMS {emg.get('rms_amplitude', 'N/A')})" if emg.get("available") else "Unrecorded"
        mov_str = f"Motion index {mov.get('mean_acceleration', 'N/A')} (surge x{mov.get('surge_ratio', 'N/A')})" if mov.get("available") else "Unrecorded"

        multi_data = [
            [Paragraph("<b>Sensor Track</b>", table_cell_bold), Paragraph("<b>Observed Physiological Value</b>", table_cell_bold), Paragraph("<b>Clinical Biomarker Relevance</b>", table_cell_bold)],
            [Paragraph("ECG (Heart Rate)", table_cell_text), Paragraph(hr_str, table_cell_text), Paragraph("Monitored for ictal autonomic tachycardia / surge.", table_cell_text)],
            [Paragraph("EMG (Deltoid Muscle)", table_cell_text), Paragraph(emg_str, table_cell_text), Paragraph("Monitored for motor, tonic, or automatism bursts.", table_cell_text)],
            [Paragraph("MOV (3D Accelerometry)", table_cell_text), Paragraph(mov_str, table_cell_text), Paragraph("Monitored for hyperkinetic or clonic movement.", table_cell_text)],
        ]
        multi_table = Table(multi_data, colWidths=[120, 180, 240])
        multi_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#E2E8F0')),
            ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#CBD5E1')),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
            ('PADDING', (0,0), (-1,-1), 4),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ]))
        elements.append(multi_table)
        elements.append(Spacer(1, 6))

        # 3. Explainable AI Features
        top_feats = analysis.get("xai_top_features", [])
        if top_feats:
            elements.append(Paragraph("3. Explainable AI — Influential Quantitative EEG Features", section_heading_style))
            elements.append(HRFlowable(width="100%", thickness=0.75, color=colors.HexColor('#CBD5E1'), spaceBefore=0, spaceAfter=4))
            feat_rows = [[Paragraph("<b>Feature Descriptor</b>", table_cell_bold), Paragraph("<b>Feature Value</b>", table_cell_bold), Paragraph("<b>Model Attribution</b>", table_cell_bold), Paragraph("<b>Influence on Seizure Prediction</b>", table_cell_bold)]]
            for f in top_feats[:5]:
                feat_rows.append([
                    Paragraph(str(f.get("feature", "")).replace("_", " ").title(), table_cell_text),
                    Paragraph(f"{float(f.get('value', 0.0)):.3f}", table_cell_text),
                    Paragraph(f"{float(f.get('contribution', 0.0)):+.4f}", table_cell_text),
                    Paragraph(f"<font color='{'#DC2626' if f.get('direction') == 'increases' else '#16A34A'}'>{f.get('direction', 'neutral').capitalize()}</font>", table_cell_text),
                ])
            feat_table = Table(feat_rows, colWidths=[150, 90, 100, 200])
            feat_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#E2E8F0')),
                ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#CBD5E1')),
                ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
                ('PADDING', (0,0), (-1,-1), 4),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ]))
            elements.append(feat_table)
            elements.append(Spacer(1, 6))

        # 4. Doctor Review & Sign-Off Block
        elements.append(Paragraph("4. Attending Physician Review & Sign-Off", section_heading_style))
        elements.append(HRFlowable(width="100%", thickness=0.75, color=colors.HexColor('#CBD5E1'), spaceBefore=0, spaceAfter=4))

        rev_content = doc_rev.get('reviewed_content', '').strip() or "Validated by reviewing physician."
        clean_rev = rev_content.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\n', '<br/>')
        elements.append(Paragraph(f"<b>Physician Diagnostic Impression:</b><br/>{clean_rev}", body_style))
        elements.append(Spacer(1, 6))

        sig_data = [
            [
                Paragraph(f"<b>Reviewing Doctor:</b><br/>{doc_name}", value_style),
                Paragraph(f"<b>Decision:</b><br/>{status_badge}", value_style),
                Paragraph("<b>Signature:</b><br/><br/>___________________________", value_style),
                Paragraph(f"<b>Date:</b><br/>{reviewed_at}", value_style),
            ]
        ]
        sig_table = Table(sig_data, colWidths=[140, 110, 160, 130])
        sig_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#FFFFFF')),
            ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#94A3B8')),
            ('PADDING', (0,0), (-1,-1), 5),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        elements.append(KeepTogether([sig_table]))
        elements.append(Spacer(1, 6))

        # 5. Clinical Disclaimer
        disc_table = Table([[
            Paragraph(f"<b>CLINICAL DECISION SUPPORT NOTICE:</b><br/>{DISCLAIMER}", disclaimer_style)
        ]], colWidths=[540])
        disc_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F1F5F9')),
            ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#CBD5E1')),
            ('PADDING', (0,0), (-1,-1), 5),
        ]))
        elements.append(KeepTogether([disc_table]))

        doc.build(elements, canvasmaker=NumberedCanvas)
        buffer.seek(0)
        return buffer.getvalue()

    except Exception as exc:
        import traceback
        traceback.print_exc()
        # Fallback raw PDF
        text = f"SEIZEIT2 CLINICAL DECISION-SUPPORT REPORT\nRef: #{report.get('report', {}).get('reference_id', 'N/A')}\nPatient: {report.get('case', {}).get('patient_name', 'N/A')}\nProbability: {report.get('analysis', {}).get('seizure_class_probability', 0.0):.1%}\nDoctor: {report.get('doctor_review', {}).get('doctor_name', 'Pending')}\nDecision: {report.get('doctor_review', {}).get('decision', 'pending')}\n\n{DISCLAIMER}"
        text_esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").encode("latin-1", "replace").decode("latin-1")
        stream = f"BT /F1 10 Tf 50 760 Td 12 TL ({text_esc.replace(chr(10), ') Tj T* (')}) Tj ET".encode("latin-1")
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        ]
        out = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for number, obj in enumerate(objects, 1):
            offsets.append(len(out))
            out.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
        xref = len(out)
        out.extend(f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode())
        for offset in offsets[1:]:
            out.extend(f"{offset:010d} 00000 n \n".encode())
        out.extend(f"trailer << /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
        return bytes(out)
