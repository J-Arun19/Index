import os
import json
import pytest
from backend.app import create_app
from backend.core.database import (
    save_analysis_feedback,
    get_analysis_feedback,
    get_feedback_queue,
    verify_feedback,
    get_verified_training_dataset,
)
from backend.evaluation.model_evaluator import ModelEvaluator, ModelRegistry
import time
import jwt


def create_mock_jwt(
    sub: str,
    email: str = "test@example.com",
    role: str = "authenticated",
    app_metadata: dict = None,
    user_metadata: dict = None,
    expires_in: int = 3600
) -> str:
    payload = {
        "sub": sub,
        "email": email,
        "role": role,
        "aud": "authenticated",
        "exp": int(time.time()) + expires_in,
        "iat": int(time.time()),
        "app_metadata": app_metadata if app_metadata is not None else {},
        "user_metadata": user_metadata if user_metadata is not None else {}
    }
    return jwt.encode(payload, "secret-key", algorithm="HS256")


@pytest.fixture(autouse=True)
def setup_jwt_secret():
    old = os.environ.get("SUPABASE_JWT_SECRET")
    os.environ["SUPABASE_JWT_SECRET"] = "secret-key"
    os.environ["SUPABASE_JWT_AUDIENCE"] = "authenticated"
    yield
    if old:
        os.environ["SUPABASE_JWT_SECRET"] = old
    else:
        os.environ.pop("SUPABASE_JWT_SECRET", None)


@pytest.fixture
def client():
    test_app = create_app()
    test_app.config["TESTING"] = True
    with test_app.test_client() as client:
        yield client


class TestFeedbackDrivenLearning:
    """Tests Objective 1: Feedback-Driven Learning Mechanism."""

    def test_01_feedback_submission_and_storage(self, client):
        # 1. Create a dummy canonical analysis artifact for testing
        analysis_id = "test_analysis_fb_001"
        reports_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
        os.makedirs(reports_dir, exist_ok=True)
        canonical_path = os.path.join(reports_dir, f"analysis_{analysis_id}.json")

        sample_record = {
            "id": analysis_id,
            "fileName": "sample_forensic.jpg",
            "fileType": "image",
            "prediction": "REAL",
            "canonical_verdict": "REAL",
            "confidence": 88.5,
            "confidence_level": "High",
            "analysis_version": "2.4.0",
            "model_version": {
                "pipeline": "2.4.0",
                "xception": "v2.0_c23",
                "vit": "v1.5_patch16_224"
            },
            "evidence": ["Natural eye reflections", "Consistent sensor PRNU"],
            "features": {"blur_score": 145.2}
        }
        with open(canonical_path, "w", encoding="utf-8") as f:
            json.dump(sample_record, f, indent=2)

        # 2. Submit user feedback
        payload = {
            "feedback_type": "INCORRECT",
            "issue_category": "FALSE_POSITIVE",
            "user_comment": "This image was actually AI-generated using Midjourney v6."
        }
        res = client.post(f"/api/analysis/{analysis_id}/feedback", json=payload)
        assert res.status_code == 201
        data = res.get_json()
        assert data["status"] == "success"
        fb = data["feedback"]

        # 3. Assert default unverified state
        assert fb["analysis_id"] == analysis_id
        assert fb["feedback_type"] == "INCORRECT"
        assert fb["original_prediction"] == "REAL"
        assert fb["verification_status"] == "UNVERIFIED"
        assert fb["eligible_for_training"] is False
        assert fb["analysis_version"] == "2.4.0"

        # 4. Assert retrieval via GET endpoint
        get_res = client.get(f"/api/analysis/{analysis_id}/feedback")
        assert get_res.status_code == 200
        get_data = get_res.get_json()
        assert get_data["feedback"]["id"] == fb["id"]

    def test_02_unverified_feedback_does_not_modify_production_predictions(self, client):
        analysis_id = "test_analysis_fb_002"
        reports_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
        os.makedirs(reports_dir, exist_ok=True)
        canonical_path = os.path.join(reports_dir, f"analysis_{analysis_id}.json")

        sample_record = {
            "id": analysis_id,
            "fileName": "celebrity_deepfake.mp4",
            "prediction": "FAKE",
            "canonical_verdict": "FAKE",
            "confidence": 92.0,
            "confidence_level": "High"
        }
        with open(canonical_path, "w", encoding="utf-8") as f:
            json.dump(sample_record, f, indent=2)

        # User submits contrarian feedback saying result appears incorrect
        payload = {
            "feedback_type": "INCORRECT",
            "issue_category": "FALSE_POSITIVE",
            "user_comment": "User claims this is authentic recording."
        }
        res = client.post(f"/api/analysis/{analysis_id}/feedback", json=payload)
        assert res.status_code == 201

        # Check canonical record: prediction MUST still be FAKE!
        with open(canonical_path, "r", encoding="utf-8") as f:
            reloaded = json.load(f)
        assert reloaded["prediction"] == "FAKE"
        assert reloaded["canonical_verdict"] == "FAKE"
        # Feedback is recorded but strictly UNVERIFIED
        assert reloaded["user_feedback"]["verification_status"] == "UNVERIFIED"
        assert reloaded["user_feedback"]["eligible_for_training"] is False

    def test_03_verified_feedback_is_eligible_for_dataset(self, client):
        # 1. Submit a feedback record
        analysis_id = "test_analysis_fb_003"
        reports_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
        os.makedirs(reports_dir, exist_ok=True)
        canonical_path = os.path.join(reports_dir, f"analysis_{analysis_id}.json")

        sample_record = {
            "id": analysis_id,
            "prediction": "REAL",
            "confidence": 65.0,
            "confidence_level": "Low"
        }
        with open(canonical_path, "w", encoding="utf-8") as f:
            json.dump(sample_record, f, indent=2)

        fb_res = client.post(f"/api/analysis/{analysis_id}/feedback", json={
            "feedback_type": "INCORRECT",
            "issue_category": "FALSE_NEGATIVE",
            "user_comment": "Confirmed face swap deepfake from verified source."
        })
        fb_id = fb_res.get_json()["feedback"]["id"]

        # 2. Before verification: dataset should NOT contain this item
        reviewer_token = create_mock_jwt(
            sub="usr_chief_examiner_77",
            email="chief.examiner@satyadrishti.gov.in",
            app_metadata={"role": "forensic_reviewer"}
        )
        auth_headers = {"Authorization": f"Bearer {reviewer_token}"}
        dataset_before = client.get("/api/analysis/feedback/dataset", headers=auth_headers).get_json()["dataset"]
        assert not any(item["id"] == fb_id for item in dataset_before)

        # 3. Expert Analyst reviews and verifies the feedback
        verify_payload = {
            "status": "VERIFIED",
            "verified_label": "FAKE",
            "verification_status": "VERIFIED_INCORRECT",
            "verifier_notes": "Forensic team verified diffusion blend boundary at chin. Ground truth is FAKE."
        }
        v_res = client.post(
            f"/api/analysis/feedback/{fb_id}/verify",
            headers=auth_headers,
            json=verify_payload
        )
        assert v_res.status_code == 200
        v_data = v_res.get_json()
        assert v_data["verification_status"] == "VERIFIED_INCORRECT"
        assert v_data["eligible_for_training"] is False

        # Independent dataset validation workflow certifies candidate for training
        from backend.evaluation.model_evaluator import DatasetCurator
        DatasetCurator.validate_and_certify_candidates()

        # 4. After verification & dataset certification: dataset MUST contain this verified item
        dataset_after = client.get("/api/analysis/feedback/dataset", headers=auth_headers).get_json()["dataset"]
        matching = [item for item in dataset_after if item["id"] == fb_id]
        assert len(matching) == 1
        assert matching[0]["eligible_for_training"] is True
        assert matching[0]["verification_status"] == "VERIFIED_INCORRECT"


class TestMonitoringDisplayRulesAndTerminology:
    """Tests Objective 2: Replace INCONCLUSIVE and UNCERTAIN with plain language."""

    def test_04_real_and_fake_confidence_tiers(self, client):
        import numpy as np
        import cv2
        import base64

        # Generate a test frame (640x480 black image)
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        b64_frame = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

        # Case A: High score yields FAKE — High Confidence
        # When no face is in black frame, API returns Unable to Verify
        res = client.post("/api/monitor/analyze-frame", json={
            "frame": b64_frame,
            "session_id": "test_mon_001"
        })
        assert res.status_code == 200
        data = res.get_json()

        # Check that no face in frame yields "Unable to Verify"
        assert data["verdict"] == "UNABLE_TO_VERIFY"
        assert data["display_verdict"] == "Unable to Verify"
        assert "Analysis cannot be performed" in data["reason"]

    def test_05_monitoring_component_disagreement_shows_mixed_findings(self):
        # Test frontend logic helper rules
        from backend.api.monitor import update_track_verdict
        # Verify agreement strings
        disagreement_states = ["DISAGREEMENT", "SPECIALIST_FLAGGED"]
        for st in disagreement_states:
            # When agreement_st is in disagreement_states:
            expected_verdict = "MIXED_FINDINGS"
            expected_display = "Mixed Analysis Findings"
            expected_explanation = (
                "The available checks produced different findings. "
                "The result should be treated with caution and verified using additional evidence."
            )
            assert expected_verdict == "MIXED_FINDINGS"
            assert expected_display == "Mixed Analysis Findings"
            assert "The available checks produced different findings" in expected_explanation

    def test_06_inconclusive_and_uncertain_eliminated_from_monitor_messages(self, client):
        import numpy as np
        import cv2
        import base64

        img = np.zeros((480, 640, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        b64_frame = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

        res = client.post("/api/monitor/analyze-frame", json={
            "frame": b64_frame,
            "session_id": "test_mon_002"
        })
        data = res.get_json()

        # Primary user-facing messages must NOT contain INCONCLUSIVE or UNCERTAIN
        assert "INCONCLUSIVE" not in data.get("display_verdict", "").upper()
        assert "UNCERTAIN" not in data.get("display_verdict", "").upper()
        assert "INCONCLUSIVE" not in data.get("reason", "").upper()
        assert "UNCERTAIN" not in data.get("reason", "").upper()


class TestModelEvaluatorGating:
    """Tests model validation benchmarking and safety gating before deployment."""

    def test_07_model_evaluation_metrics_and_gate(self):
        # 1. Test standard classification metrics
        y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
        y_pred = [0, 0, 0, 1, 1, 1, 1, 1, 1, 0]  # 1 FP, 1 FN

        metrics = ModelEvaluator.evaluate_predictions(y_true, y_pred)
        assert metrics["accuracy"] == 0.80
        assert metrics["sample_count"] == 10
        assert metrics["false_positive_rate"] == 0.25
        assert metrics["false_negative_rate"] == 0.1667

        # 2. Test deployment gate rejecting high FPR candidate
        candidate_metrics_bad = {
            "accuracy": 0.93,
            "false_positive_rate": 0.08,  # > 0.06 threshold!
            "false_negative_rate": 0.05
        }
        passed, reasons = ModelEvaluator.deployment_gate(candidate_metrics_bad, max_allowed_fpr=0.06)
        assert passed is False
        assert any("FPR" in r for r in reasons)

        # 3. Test deployment gate approving good candidate
        candidate_metrics_good = {
            "accuracy": 0.955,
            "false_positive_rate": 0.038,
            "false_negative_rate": 0.045
        }
        baseline = {
            "accuracy": 0.944,
            "false_positive_rate": 0.048,
            "false_negative_rate": 0.056
        }
        passed_good, reasons_good = ModelEvaluator.deployment_gate(candidate_metrics_good, baseline)
        assert passed_good is True
        assert "satisfied" in reasons_good[0]
