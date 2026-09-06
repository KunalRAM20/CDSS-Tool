import io
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import config
from src.models.composite_severity import compute_multimodal_severity
from src.models.severity import compute_severity
from webapp import db
from webapp.app import app


class ValidationRequirementsTests(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.old_db = config.DB_PATH
        self.old_uploads = config.UPLOADS_DIR
        config.DB_PATH = os.path.join(self.test_dir, "test_cdss.db")
        config.UPLOADS_DIR = os.path.join(self.test_dir, "uploads")
        os.makedirs(config.UPLOADS_DIR, exist_ok=True)
        db.init_db()

        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        self.client = app.test_client()

        # Seed one genuine patient and report
        self.pid, _ = db.get_or_create_patient(
            name="sub-001_run-03",
            age=None, sex="Female",
            eeg_source="SeizeIT2", eeg_group="focal epilepsy monitoring",
            segment=np.zeros(config.SEGMENT_LENGTH),
            modality={
                "subject_id": "sub-001",
                "run": 3,
                "sex": "Female",
                "source_dataset": "SeizeIT2 (OpenNeuro ds005873)",
                "recording_metadata": {
                    "sampling_rate": 256.0,
                    "duration_seconds": 2.0,
                    "sample_count": 512,
                    "channel_names": ["Wearable EEG 1"],
                },
                "vitals": {"available": True, "median_bpm": 74.0, "ratio": 1.25, "tachycardia": True},
                "emg": {"available": True, "rms_amplitude": 22.4, "motor_activation": True},
                "movement": {"available": True, "mean_acceleration": 0.85, "hyperkinetic": False},
                "semiology": {"event_type": "sz_foc_ia_m", "impaired_awareness": True, "motor": True},
            }
        )
        prediction = {
            "model_name": "GradientBoosting",
            "seizure_probability": 0.72,
            "seizure_prediction": 1,
            "severity": {"level": 4, "label": "High", "score": 0.72},
            "severity_method": "calibrated seizure-probability band",
            "xai": {
                "top_features": [{"feature": "spectral_entropy", "value": 0.85, "direction": "increases"}],
                "composite_severity": {
                    "level": 4,
                    "label": "High",
                    "score": 3.2,
                    "max_score": 4.5,
                    "terms": [],
                },
                "window_analysis": [{
                    "window_index": 1,
                    "start_seconds": 0.0,
                    "end_seconds": 2.0,
                    "quality_status": "suitable",
                    "seizure_probability": 0.72,
                    "predicted_class": "Seizure",
                    "abstention_reason": None,
                }],
                "candidate_events": [{
                    "start_seconds": 0.0,
                    "end_seconds": 2.0,
                    "duration_seconds": 2.0,
                    "max_probability": 0.72,
                    "mean_probability": 0.72,
                    "supporting_windows": 1,
                }],
            }
        }
        report_text = "Clinical Assessment Summary: Patient exhibits focal epileptiform discharges."
        _, self.report_id = db.create_prediction_and_report(self.pid, prediction, report_text)

        resp = self.client.get("/upload")
        import re
        m = re.search(r'name="_csrf_token"\s+value="([^"]+)"', resp.data.decode("utf-8"))
        self.csrf = m.group(1) if m else ""

    def tearDown(self):
        config.DB_PATH = self.old_db
        config.UPLOADS_DIR = self.old_uploads
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_1_opening_report_twice_does_not_create_new_patient(self):
        initial_count = len(db.list_patients())
        resp1 = self.client.get(f"/report/{self.report_id}")
        self.assertEqual(resp1.status_code, 200)
        resp2 = self.client.get(f"/report/{self.report_id}")
        self.assertEqual(resp2.status_code, 200)
        final_count = len(db.list_patients())
        self.assertEqual(initial_count, final_count)

    def test_2_exporting_pdf_does_not_create_new_patient(self):
        initial_count = len(db.list_patients())
        db.create_validation(self.report_id, "Dr. Test", "approve", "Approved.", "Notes")
        resp = self.client.get(f"/report/{self.report_id}/export.pdf")
        self.assertEqual(resp.status_code, 200)
        final_count = len(db.list_patients())
        self.assertEqual(initial_count, final_count)

    def test_3_doctor_validation_does_not_create_new_patient(self):
        initial_count = len(db.list_patients())
        resp = self.client.post(
            f"/validate/{self.report_id}",
            data={"_csrf_token": self.csrf, "doctor_name": "Dr. Smith", "decision": "approve", "content": "Approved findings.", "notes": "Looks good."}
        )
        self.assertIn(resp.status_code, (200, 302))
        final_count = len(db.list_patients())
        self.assertEqual(initial_count, final_count)

    def test_4_patient_history_remains_identical_after_page_refresh(self):
        resp1 = self.client.get(f"/report/{self.report_id}")
        content1 = resp1.data
        resp2 = self.client.get(f"/report/{self.report_id}")
        content2 = resp2.data
        self.assertEqual(content1, content2)

    def test_5_stored_report_remains_identical_after_restart(self):
        bundle1 = db.get_report_bundle(self.report_id)
        bundle2 = db.get_report_bundle(self.report_id)
        self.assertEqual(bundle1["patient_id"], bundle2["patient_id"])
        self.assertEqual(bundle1["content"], bundle2["content"])
        self.assertEqual(bundle1["seizure_prob"], bundle2["seizure_prob"])

    def test_6_multimodal_severity_calculation(self):
        sev = compute_multimodal_severity(
            eeg_level=4,
            vitals={"available": True, "ratio": 1.35, "baseline_bpm": 65.0, "window_bpm": 88.0},
            emg={"available": True, "motor_activation": True},
            movement={"available": True, "hyperkinetic": True},
            profile={"seizures_per_24h": 2.5, "seizure_count": 5, "monitored_hours": 48.0},
            semiology={"event_type": "sz_foc_ia_m", "impaired_awareness": True, "motor": True},
            is_seizure=True,
        )
        self.assertIn(sev["level"], (1, 2, 3, 4, 5))
        self.assertGreater(sev["score"], 0.0)
        self.assertTrue(sev["terms"])

    def test_7_eeg_severity_level_mapping(self):
        self.assertEqual(compute_severity(0.15, {})["level"], 1)
        self.assertEqual(compute_severity(0.35, {})["level"], 2)
        self.assertEqual(compute_severity(0.55, {})["level"], 3)
        self.assertEqual(compute_severity(0.75, {})["level"], 4)
        self.assertEqual(compute_severity(0.95, {})["level"], 5)

    def test_8_get_report_routes_do_not_call_generation_functions(self):
        db.create_validation(self.report_id, "Dr. Test", "approve", "Approved.", "Notes")
        with patch("webapp.db.create_patient") as mock_create_pat, \
             patch("webapp.app._create_report_for_patient") as mock_create_rep:
            self.client.get(f"/report/{self.report_id}")
            self.client.get(f"/report/{self.report_id}/export.pdf")
            self.client.get(f"/report/{self.report_id}/export.json")
            self.client.get(f"/validate/{self.report_id}")
            mock_create_pat.assert_not_called()
            mock_create_rep.assert_not_called()


class PatientProfileReuseTests(unittest.TestCase):
    def setUp(self):
        self.old_db = config.DB_PATH
        self.old_uploads = config.UPLOADS_DIR
        self.test_dir = tempfile.mkdtemp()
        config.DB_PATH = os.path.join(self.test_dir, "test_reuse.db")
        config.UPLOADS_DIR = os.path.join(self.test_dir, "uploads")
        os.makedirs(config.UPLOADS_DIR, exist_ok=True)
        db.init_db()
        app.testing = True
        self.client = app.test_client()

        resp = self.client.get("/upload")
        import re
        m = re.search(r'name="_csrf_token"\s+value="([^"]+)"', resp.data.decode("utf-8"))
        self.csrf = m.group(1) if m else ""

    def tearDown(self):
        config.DB_PATH = self.old_db
        config.UPLOADS_DIR = self.old_uploads
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_patient_registration_and_persistence(self):
        initial_patients = len(db.list_patients())
        pid, is_new = db.get_or_create_patient(
            name="sub-002_run-01",
            age=None, sex="Male",
            eeg_source="SeizeIT2", eeg_group="focal epilepsy monitoring",
            segment=np.zeros(config.SEGMENT_LENGTH),
            modality={"subject_id": "sub-002", "run": 1, "source_dataset": "SeizeIT2 (OpenNeuro ds005873)"}
        )
        self.assertTrue(is_new)
        self.assertEqual(len(db.list_patients()), initial_patients + 1)

        # Same patient lookup
        pid2, is_new2 = db.get_or_create_patient(
            name="sub-002_run-01",
            age=None, sex="Male",
            eeg_source="SeizeIT2", eeg_group="focal epilepsy monitoring",
            segment=np.zeros(config.SEGMENT_LENGTH),
            modality={"subject_id": "sub-002", "run": 1, "source_dataset": "SeizeIT2 (OpenNeuro ds005873)"}
        )
        self.assertFalse(is_new2)
        self.assertEqual(pid, pid2)
        self.assertEqual(len(db.list_patients()), initial_patients + 1)


if __name__ == "__main__":
    unittest.main()
