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
    mark_feedback_used_for_training,
)
from backend.evaluation.model_evaluator import (
    ModelEvaluator,
    ModelRegistry,
    DatasetCurator,
    DEFAULT_BASELINE_METRICS,
)
from backend.training.feedback_retraining_pipeline import run_candidate_retraining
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


class TestVerifiedFeedbackLearningPipeline:
    """
    Validates the complete verified Human-in-the-Loop feedback learning pipeline
    in SatyaDrishti according to rigorous audit compliance.
    """

    def test_01_feedback_storage_and_provenance(self, client):
        """
        Requirement 1: Store analysis ID, predicted verdict, confidence level,
        user-selected correction, optional reason, timestamp and media reference.
        Initial status must be PENDING and original prediction must be preserved.
        """
        analysis_id = "test_audit_case_001"
        reports_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
        os.makedirs(reports_dir, exist_ok=True)
        canonical_path = os.path.join(reports_dir, f"analysis_{analysis_id}.json")

        sample_record = {
            "id": analysis_id,
            "fileName": "suspect_interview.mp4",
            "file_path": "uploads/videos/suspect_interview.mp4",
            "fileType": "video",
            "prediction": "REAL",
            "canonical_verdict": "REAL",
            "confidence": 84.0,
            "confidence_level": "Moderate",
            "analysis_version": "2.4.0",
            "evidence": ["Natural eye blink rhythm", "Minor compression noise"]
        }
        with open(canonical_path, "w", encoding="utf-8") as f:
            json.dump(sample_record, f, indent=2)

        payload = {
            "feedback_type": "INCORRECT",
            "user_correction": "FAKE",
            "issue_category": "FALSE_NEGATIVE",
            "user_comment": "This video is a deepfake created with Wav2Lip lip-sync manipulation.",
            "reason": "Wav2Lip lip-sync artifact observed around teeth"
        }
        res = client.post(f"/api/analysis/{analysis_id}/feedback", json=payload)
        assert res.status_code == 201
        data = res.get_json()
        fb = data["feedback"]

        # Validate stored fields
        assert fb["analysis_id"] == analysis_id
        assert fb["original_prediction"] == "REAL"
        assert fb["predicted_verdict"] == "REAL"
        assert fb["confidence"] == 84.0
        assert fb["confidence_level"] == "Moderate"
        assert fb["user_correction"] == "FAKE"
        assert fb["user_comment"] == payload["user_comment"]
        assert fb["reason"] == payload["reason"]
        assert fb["media_reference"] == "uploads/videos/suspect_interview.mp4"
        assert fb["status"] == "PENDING"
        assert fb["verification_status"] in ("PENDING", "UNVERIFIED")
        assert fb["verified_label"] is None
        assert fb["eligible_for_training"] is False
        assert "created_at" in fb

        # Verify original prediction is preserved and unchanged
        with open(canonical_path, "r", encoding="utf-8") as f:
            reloaded = json.load(f)
        assert reloaded["prediction"] == "REAL"
        assert reloaded["canonical_verdict"] == "REAL"

    def test_02_admin_feedback_review_and_labeling(self, client):
        """
        Requirement 2: Authorized reviewer inspects disputed cases and assigns
        verified REAL, FAKE or UNVERIFIED labels with reviewer notes and timestamp.
        Unverified user opinion is never treated as ground truth.
        """
        analysis_id = "test_audit_case_002"
        reports_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
        canonical_path = os.path.join(reports_dir, f"analysis_{analysis_id}.json")

        sample_record = {
            "id": analysis_id,
            "prediction": "REAL",
            "confidence": 72.0,
            "confidence_level": "Moderate"
        }
        with open(canonical_path, "w", encoding="utf-8") as f:
            json.dump(sample_record, f, indent=2)

        # 1. User submits dispute
        fb_res = client.post(f"/api/analysis/{analysis_id}/feedback", json={
            "feedback_type": "INCORRECT",
            "user_correction": "FAKE",
            "user_comment": "User claims this is deepfake."
        })
        fb_id = fb_res.get_json()["feedback"]["id"]

        # 2. Before review: status is PENDING and NOT eligible for training
        reviewer_token = create_mock_jwt(
            sub="usr_sharma_99",
            email="dr.sharma@satyadrishti.gov.in",
            app_metadata={"role": "forensic_reviewer"}
        )
        queue_res = client.get(
            "/api/analysis/feedback/queue?status=PENDING",
            headers={"Authorization": f"Bearer {reviewer_token}"}
        )
        assert queue_res.status_code == 200
        pending_items = queue_res.get_json()["queue"]
        assert any(item["id"] == fb_id for item in pending_items)

        # 3. Reviewer determination: assigns verified FAKE label
        review_res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {reviewer_token}"},
            json={
                "status": "VERIFIED",
                "verified_label": "FAKE",
                "verifier_notes": "Forensic lab confirmed high-frequency blending seam at lip margin."
            }
        )
        assert review_res.status_code == 200
        rev_data = review_res.get_json()
        assert rev_data["review_status"] == "VERIFIED"
        assert rev_data["verified_label"] == "FAKE"
        assert rev_data["eligible_for_training"] is False

        # 4. Check updated record
        updated_fb = client.get(f"/api/analysis/{analysis_id}/feedback").get_json()["feedback"]
        assert updated_fb["status"] == "VERIFIED"
        assert updated_fb["verified_label"] == "FAKE"
        assert updated_fb["verified_by"] == "dr.sharma@satyadrishti.gov.in"
        assert updated_fb["verifier_notes"] is not None
        assert updated_fb["verified_at"] is not None

    def test_03_reviewer_rejection_of_unfounded_dispute(self, client):
        """
        Confirms that when a dispute is rejected/dismissed by a reviewer,
        it is marked REJECTED and strictly excluded from training datasets.
        """
        analysis_id = "test_audit_case_003"
        reports_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
        canonical_path = os.path.join(reports_dir, f"analysis_{analysis_id}.json")

        with open(canonical_path, "w", encoding="utf-8") as f:
            json.dump({"id": analysis_id, "prediction": "FAKE", "confidence": 96.0}, f)

        # User falsely claims deepfake is real
        fb_res = client.post(f"/api/analysis/{analysis_id}/feedback", json={
            "feedback_type": "INCORRECT",
            "user_correction": "REAL",
            "user_comment": "User claims false positive."
        })
        fb_id = fb_res.get_json()["feedback"]["id"]

        # Reviewer rejects dispute
        reviewer_token = create_mock_jwt(
            sub="usr_lead_examiner_88",
            email="lead.examiner@satyadrishti.gov.in",
            app_metadata={"role": "lead_examiner"}
        )
        rev_res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {reviewer_token}"},
            json={
                "status": "REJECTED",
                "verifier_notes": "Forensic confirmation: multiple warp anomalies confirm synthetic manipulation. Dispute dismissed."
            }
        )
        assert rev_res.status_code == 200
        rev_data = rev_res.get_json()
        assert rev_data["review_status"] == "REJECTED"
        assert rev_data["eligible_for_training"] is False

    def test_04_training_dataset_curation_deduplication_and_zero_leakage(self, client):
        """
        Requirement 3: Training dataset preparation only includes verified samples,
        prevents duplicates, eliminates train/eval leakage, and tracks provenance.
        """
        version = f"test_ds_{os.getpid()}_v1"
        manifest = DatasetCurator.curate_verified_dataset(dataset_version=version, train_ratio=0.8)

        assert manifest["dataset_version"] == version
        assert "class_distribution" in manifest
        assert manifest["leakage_audit"]["overlap_count"] == 0
        assert manifest["leakage_audit"]["status"] == "PASSED_ZERO_LEAKAGE"

        # Verify train and evaluation splits have disjoint sets of IDs
        train_ids = {s["id"] for s in manifest["training_samples"]}
        eval_ids = {s["id"] for s in manifest["evaluation_samples"]}
        assert train_ids.isdisjoint(eval_ids)

        # Verify manifest file is saved on disk
        saved_path = os.path.join(DatasetCurator.DATASETS_DIR, f"verified_dataset_{version}.json")
        assert os.path.exists(saved_path)

    def test_05_manual_candidate_retraining_workflow(self):
        """
        Requirement 4: Manually triggered retraining workflow.
        Never runs automatically. Saves checkpoint in isolated candidate storage.
        Production model remains unchanged.
        """
        candidate_v = f"test-candidate-{os.getpid()}"
        dataset_v = "v1.0_verified"

        # Check current production model before retraining
        reg_before = ModelRegistry.get_registry()
        prod_before = reg_before.get("production_version")

        # Run controlled retraining pipeline for 1 epoch
        run_data = run_candidate_retraining(
            candidate_version=candidate_v,
            dataset_version=dataset_v,
            epochs=1,
            batch_size=4,
            learning_rate=1e-4,
            device_str="cpu"
        )

        assert run_data["candidate_version"] == candidate_v
        assert run_data["status"] == "TRAINING_COMPLETED"
        assert os.path.exists(run_data["checkpoint_path"])
        assert len(run_data["training_trajectory"]["epoch_losses"]) == 1

        # Assert production model is strictly UNCHANGED
        reg_after = ModelRegistry.get_registry()
        assert reg_after["production_version"] == prod_before
        assert reg_after["models"][candidate_v]["status"] == "CANDIDATE"

    def test_06_model_evaluation_and_safety_deployment_gate(self):
        """
        Requirement 5: Evaluate candidate against independent test dataset,
        report classification metrics, compare with production model, and
        enforce safety deployment gate.
        """
        candidate_v = f"test-candidate-eval-{os.getpid()}"
        ModelRegistry.register_candidate_model(
            version=candidate_v,
            metrics={"epochs": 2, "train_loss": 0.28}
        )

        # Case A: Candidate with acceptable metrics (Passes Gate)
        y_true = [0] * 50 + [1] * 50
        y_pred = [0] * 48 + [1] * 2 + [1] * 47 + [0] * 3  # 2 FP (4%), 3 FN (6%)
        report_pass = ModelEvaluator.evaluate_candidate_model(
            candidate_version=candidate_v,
            ground_truth=y_true,
            predictions=y_pred
        )
        assert report_pass["gate_passed"] is True
        assert report_pass["evaluation_status"] == "CANDIDATE_PASSED_EVALUATION"
        assert report_pass["metrics"]["false_positive_rate"] <= 0.05
        assert report_pass["metrics"]["false_negative_rate"] <= 0.06

        # Case B: Candidate with high False Positive Rate (Fails Gate)
        y_pred_bad = [0] * 43 + [1] * 7 + [1] * 48 + [0] * 2  # 7 FP (14% > 5% gate)
        report_fail = ModelEvaluator.evaluate_candidate_model(
            candidate_version=candidate_v,
            ground_truth=y_true,
            predictions=y_pred_bad
        )
        assert report_fail["gate_passed"] is False
        assert report_fail["evaluation_status"] == "REJECTED_GATE_FAILED"
        assert any("FPR" in r for r in report_fail["gate_reasons"])

    def test_07_controlled_deployment_and_rollback(self):
        """
        Requirement 6: Controlled deployment with administrator sign-off
        and guaranteed rollback capability.
        """
        candidate_v = f"test-candidate-prod-{os.getpid()}"
        ModelRegistry.register_candidate_model(
            version=candidate_v,
            metrics={"status": "CANDIDATE_PASSED_EVALUATION", "accuracy": 0.952, "gate_passed": True}
        )

        reg = ModelRegistry.get_registry()
        original_prod = reg["production_version"]

        # 1. Promote candidate to production
        promoted = ModelRegistry.promote_to_production(
            version=candidate_v,
            approved_by="Auditor Admin",
            approval_notes="Met all benchmark standards"
        )
        assert promoted is True

        reg_promoted = ModelRegistry.get_registry()
        assert reg_promoted["production_version"] == candidate_v
        assert reg_promoted["models"][candidate_v]["status"] == "PRODUCTION"
        assert reg_promoted["models"][original_prod]["status"] == "ARCHIVED_PREVIOUS"

        # 2. Rollback to previous model
        rollback_res = ModelRegistry.rollback_to_previous(
            approved_by="Auditor Admin",
            reason="Sanity check rollback test"
        )
        assert rollback_res["restored_version"] == original_prod
        assert rollback_res["demoted_version"] == candidate_v

        reg_rolled = ModelRegistry.get_registry()
        assert reg_rolled["production_version"] == original_prod
        assert reg_rolled["models"][original_prod]["status"] == "PRODUCTION"
        assert reg_rolled["models"][candidate_v]["status"] == "ROLLED_BACK"

    def test_08_transparent_user_feedback_messaging(self, client):
        """
        Requirement 7: Transparent messaging. Shows users feedback is received,
        queued for human review, and production models remain unchanged.
        """
        analysis_id = "test_audit_case_004"
        reports_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
        canonical_path = os.path.join(reports_dir, f"analysis_{analysis_id}.json")

        with open(canonical_path, "w", encoding="utf-8") as f:
            json.dump({"id": analysis_id, "prediction": "REAL", "confidence": 90.0}, f)

        res = client.post(f"/api/analysis/{analysis_id}/feedback", json={
            "feedback_type": "CORRECT",
            "user_comment": "Confirmed genuine camera recording."
        })
        assert res.status_code == 201
        data = res.get_json()

        # Assert transparent messaging: NO claims of automatic AI learning
        assert "Production models remain unchanged" in data["message"]
        assert "queued for expert forensic review" in data["message"]
        assert "AI has learned" not in data["message"]
