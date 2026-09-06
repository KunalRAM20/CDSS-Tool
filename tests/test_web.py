import io
import json
import os
import shutil
import unittest
from unittest.mock import patch

import numpy as np

import config
from webapp import db
from webapp.app import app


def _prediction():
    return {
        "seizure_probability": 0.88,
        "seizure_prediction": 1,
        "prediction_label": "Seizure",
        "decision_threshold": 0.193,
        "operating_point": "balanced",
        "severity": {
            "level": 5,
            "label": "Very high",
            "score": 0.88,
            "seizure_probability": 0.88,
            "intensity": 0.2,
            "grading_basis": "calibrated seizure-probability band",
        },
        "features": {"mean": 0.0, "variance": 1.0},
        "feature_vector": np.zeros(44),
        "model_name": "GradientBoosting",
        "data_source": "SeizeIT2 (OpenNeuro ds005873)",
    }


class WebWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.old_db = config.DB_PATH
        self.old_uploads = config.UPLOADS_DIR
        fixture_root = os.path.join(config.ROOT_DIR, "tests")
        config.DB_PATH = os.path.join(fixture_root, ".web-workflow-test.db")
        config.UPLOADS_DIR = os.path.join(
            fixture_root, ".web-workflow-uploads")
        if os.path.exists(config.DB_PATH):
            os.remove(config.DB_PATH)
        shutil.rmtree(config.UPLOADS_DIR, ignore_errors=True)
        os.makedirs(config.UPLOADS_DIR, exist_ok=True)
        db.init_db()
        app.config.update(TESTING=True, SECRET_KEY="test-secret")
        self.client = app.test_client()
        self.client.get("/upload")
        with self.client.session_transaction() as session:
            self.csrf = session["_csrf_token"]

    def tearDown(self):
        if os.path.exists(config.DB_PATH):
            os.remove(config.DB_PATH)
        shutil.rmtree(config.UPLOADS_DIR, ignore_errors=True)
        config.DB_PATH = self.old_db
        config.UPLOADS_DIR = self.old_uploads

    def _patient(self, name="José Smith", *, legacy=False, segment=None):
        if segment is None:
            segment = np.sin(np.linspace(0, 50, config.SEGMENT_LENGTH))
        modality = ({"age": 55, "sex": "Female"} if legacy else {
            "age": None,
            "sex": None,
            "prediction_supported": True,
            "source_dataset": "SeizeIT2 (OpenNeuro ds005873)",
            "recording_metadata": {
                "format": "edf",
                "sampling_rate": 256.0,
                "sample_count": int(segment.size),
                "channel_count": 1,
                "channel_names": ["Wearable EEG 1"],
            },
            "data_provenance": {
                "EEG": "SeizeIT2 / upload",
                "clinical_fields": "not provided",
                "model_inputs": ["EEG"],
            },
        })
        return db.create_patient(
            name, modality.get("age"), modality.get("sex"), "SeizeIT2",
            "uploaded recording", segment, modality)

    def _model_patches(self):
        return (
            patch("webapp.app._model_meta", return_value={
                "data_source": "SeizeIT2 (OpenNeuro ds005873)", "segment_length": config.SEGMENT_LENGTH}),
            patch("webapp.app.PREDICTOR.predict_segment",
                  return_value=_prediction()),
            patch("webapp.app.explain", return_value={
                "method": "test", "top_features": [{"feature": "spectral_entropy", "value": 0.8, "direction": "increases"}]}),
            patch("webapp.app.generate_report", return_value="test report"),
        )

    def test_unknown_name_creates_nothing(self):
        response = self.client.post("/upload", data={
            "_csrf_token": self.csrf, "patient_name": "Missing Person"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"No data is provided with this name.", response.data)
        self.assertEqual(db.dashboard_stats()["predictions"], 0)

    def test_exact_casefolded_name_creates_report_without_new_patient(self):
        self._patient()
        patches = self._model_patches()
        with patches[0], patches[1], patches[2], patches[3]:
            response = self.client.post("/upload", data={
                "_csrf_token": self.csrf, "patient_name": "JOSÉ SMITH"},
                follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Clinical Assessment Report", response.data)
        stats = db.dashboard_stats()
        self.assertEqual(stats["patients"], 1)
        self.assertEqual(stats["predictions"], 1)
        self.assertEqual(stats["reports"], 1)

    def test_duplicate_name_requires_patient_id(self):
        self._patient("Same Name")
        self._patient("same name")
        response = self.client.post("/upload", data={
            "_csrf_token": self.csrf, "patient_name": "SAME NAME"})
        self.assertIn(b"More than one registered patient", response.data)
        self.assertEqual(db.dashboard_stats()["predictions"], 0)

    def test_manual_registration_does_not_invent_age_or_sex(self):
        eeg = "\n".join(str(round(np.sin(i * 0.1), 4)) for i in range(config.SEGMENT_LENGTH)).encode("ascii")
        with patch("webapp.app._model_meta", return_value={
                "data_source": "SeizeIT2 (OpenNeuro ds005873)", "segment_length": config.SEGMENT_LENGTH}):
            response = self.client.post(
                "/patients/register",
                data={
                    "_csrf_token": self.csrf,
                    "case_source": "manual",
                    "name": "Registered Person",
                    "eeg_sampling_rate": "256.0",
                    "eeg_file": (io.BytesIO(eeg), "eeg.txt"),
                },
                content_type="multipart/form-data")
        self.assertEqual(response.status_code, 302)
        patient = db.find_patients_by_exact_name("registered person")[0]
        modality = json.loads(patient["modality_json"])
        self.assertIsNone(patient["age"])
        self.assertIsNone(patient["sex"])
        self.assertIsNone(modality["age"])
        self.assertIsNone(modality["sex"])
        self.assertEqual(len(json.loads(patient["segment_json"])), config.SEGMENT_LENGTH)

    def test_upload_route_accepts_eeg_file_without_name_lookup(self):
        eeg = "\n".join(str(round(np.sin(i * 0.1), 4)) for i in range(config.SEGMENT_LENGTH)).encode("ascii")
        with patch("webapp.app._model_meta", return_value={
                "data_source": "SeizeIT2 (OpenNeuro ds005873)", "segment_length": config.SEGMENT_LENGTH}):
            response = self.client.post(
                "/upload",
                data={
                    "_csrf_token": self.csrf,
                    "eeg_file": (io.BytesIO(eeg), "sample.txt"),
                    "eeg_sampling_rate": "256.0",
                },
                content_type="multipart/form-data",
                follow_redirects=False)
        self.assertEqual(response.status_code, 302)
        self.assertGreaterEqual(db.dashboard_stats()["patients"], 1)

    def test_long_recording_creates_window_analysis_payload(self):
        long_segment = np.sin(np.linspace(0, 150, config.SEGMENT_LENGTH * 3))
        patient_id = self._patient("Windowed Case", segment=long_segment)
        patches = self._model_patches()
        with patches[0], patches[1], patches[2], patches[3]:
            response = self.client.post(
                f"/predict/{patient_id}",
                data={"_csrf_token": self.csrf},
                follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Window-Level EEG Analysis", response.data)

        report = db.list_reports()[0]
        bundle = db.get_report_bundle(report["report_id"])
        xai = json.loads(bundle["xai_json"])
        self.assertTrue(xai.get("window_analysis"))
        self.assertIn("candidate_events", xai)

    def test_seizeit2_subject_registration(self):
        response = self.client.post(
            "/patients/register",
            data={
                "_csrf_token": self.csrf,
                "case_source": "seizeit2",
                "seizeit2_subject": "sub-001",
                "seizeit2_run": "1",
                "name": "Test-SeizeIT2-sub001",
            },
            follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"registered successfully", response.data)
        patient = db.find_patients_by_exact_name("test-seizeit2-sub001")[0]
        modality = json.loads(patient["modality_json"])
        self.assertEqual(modality["subject_id"], "sub-001")
        self.assertEqual(modality["run"], 1)

    def test_nonfinite_clinical_number_is_rejected(self):
        response = self.client.post(
            "/patients/register",
            data={
                "_csrf_token": self.csrf,
                "case_source": "manual",
                "name": "Invalid Numbers",
                "heart_rate_bpm": "NaN",
            },
            follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"must be a finite number", response.data)
        self.assertEqual(db.dashboard_stats()["patients"], 0)

    def test_delete_confirmation_and_cascade(self):
        patient_id = self._patient("Delete Me")
        prediction = _prediction()
        prediction.pop("feature_vector")
        prediction["xai"] = {"method": "test", "top_features": []}
        _, report_id = db.create_prediction_and_report(
            patient_id, prediction, "report")
        db.create_validation(report_id, "Dr Test", "approve", "", "")

        wrong = self.client.post(
            f"/patients/{patient_id}/delete",
            data={"_csrf_token": self.csrf, "confirmation": "999"})
        self.assertEqual(wrong.status_code, 302)
        self.assertIsNotNone(db.get_patient(patient_id))

        deleted = self.client.post(
            f"/patients/{patient_id}/delete",
            data={"_csrf_token": self.csrf,
                  "confirmation": str(patient_id)})
        self.assertEqual(deleted.status_code, 302)
        self.assertIsNone(db.get_patient(patient_id))
        self.assertEqual(db.dashboard_stats()["patients"], 0)

    def test_failed_upload_removal_stays_in_retry_queue(self):
        patient_id = self._patient("Locked Upload")
        patient_dir = os.path.join(config.UPLOADS_DIR, str(patient_id))
        os.makedirs(patient_dir, exist_ok=True)
        stored_path = os.path.join(patient_dir, "locked.bin")
        with open(stored_path, "wb") as handle:
            handle.write(b"test")
        db.create_case_file(
            patient_id, "EEG", "locked.bin", stored_path,
            "application/octet-stream", 4, "user upload")

        with patch("webapp.app.os.remove",
                   side_effect=PermissionError("file is locked")):
            response = self.client.post(
                f"/patients/{patient_id}/delete",
                data={"_csrf_token": self.csrf,
                      "confirmation": str(patient_id)})

        self.assertEqual(response.status_code, 302)
        self.assertIsNone(db.get_patient(patient_id))
        queued = db.list_pending_file_deletions()
        self.assertEqual(len(queued), 1)
        self.assertEqual(queued[0]["stored_path"], stored_path)
        self.assertIn("locked", queued[0]["last_error"])

    def test_missing_csrf_is_rejected(self):
        response = self.client.post(
            "/upload", data={"patient_name": "Anyone"})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
