import os
import json
import uuid
import pytest
from unittest.mock import MagicMock, patch
from backend.app import create_app
from backend.services.database_service import DatabaseService
from backend.core.database import (
    save_analysis_feedback,
    get_analysis_feedback,
    verify_feedback,
    FeedbackPersistenceResult
)


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def _create_mock_canonical_analysis(analysis_id: str, prediction: str = "FAKE", confidence: float = 88.0, user_id: str = "usr_test_default"):
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    reports_dir = os.path.join(backend_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    fpath = os.path.join(reports_dir, f"analysis_{analysis_id}.json")
    data = {
        "id": analysis_id,
        "prediction": prediction,
        "canonical_verdict": prediction,
        "confidence": confidence,
        "confidence_level": "High",
        "file_path": f"uploads/images/{analysis_id}.jpg",
        "fileName": f"{analysis_id}.jpg",
        "user_id": user_id,
        "analysis_version": "2.4.0",
        "evidence": ["Facial warping anomaly"]
    }
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return fpath


class TestFeedbackPersistence:
    """
    Comprehensive tests for SatyaDrishti Phase 1: Production-Safe Supabase Feedback Persistence.
    Covers all 10 required audit scenarios.
    """

    def test_01_successful_supabase_feedback_insertion(self):
        """
        Test 1: Successful Supabase feedback insertion.
        Asserts payload sanitization against schema and successful upsert.
        """
        mock_client = MagicMock()
        mock_table = MagicMock()
        mock_upsert = MagicMock()
        mock_execute = MagicMock()

        mock_client.table.return_value = mock_table
        mock_table.upsert.return_value = mock_upsert
        mock_upsert.execute.return_value = mock_execute

        with patch("backend.services.supabase_service.SupabaseService.get_client", return_value=mock_client):
            feedback_data = {
                "id": "fb_test_insert_01",
                "analysis_id": "an_test_01",
                "user_id": "3e9b11e2-1234-4567-89ab-cdef01234567",
                "feedback_type": "INCORRECT",
                "user_correction": "REAL",
                "user_comment": "Authentic photograph",
                "reason": "Authentic photograph",
                "original_prediction": "FAKE",
                "predicted_verdict": "FAKE",
                "confidence": 91.5,
                "confidence_level": "High",
                "media_reference": "uploads/images/an_test_01.jpg",
                "status": "PENDING",
                "verification_status": "UNVERIFIED",
                "eligible_for_training": False,
                "created_at": "2026-11-04T12:00:00Z"
            }
            success = DatabaseService.save_analysis_feedback(feedback_data)
            assert success is True
            mock_client.table.assert_called_with("analysis_feedback")

            # Verify that only valid columns were passed to upsert (e.g. reason/predicted_verdict omitted)
            call_args = mock_table.upsert.call_args[0][0]
            assert "reason" not in call_args
            assert "predicted_verdict" not in call_args
            assert call_args["original_prediction"] == "FAKE"
            assert call_args["user_comment"] == "Authentic photograph"
            assert call_args["user_id"] == "3e9b11e2-1234-4567-89ab-cdef01234567"

    def test_02_successful_feedback_retrieval_from_supabase(self):
        """
        Test 2: Successful feedback retrieval from Supabase.
        """
        mock_record = {
            "id": "fb_test_retrieval_02",
            "analysis_id": "an_test_02",
            "user_id": "usr_42",
            "feedback_type": "CORRECT",
            "user_correction": "REAL",
            "status": "PENDING",
            "eligible_for_training": False
        }
        mock_client = MagicMock()
        mock_client.table.return_value.select.return_value.eq.return_value.order.return_value.limit.return_value.execute.return_value.data = [mock_record]

        with patch("backend.services.supabase_service.SupabaseService.get_client", return_value=mock_client):
            res = DatabaseService.get_analysis_feedback("an_test_02")
            assert res is not None
            assert res["id"] == "fb_test_retrieval_02"
            assert res["feedback_type"] == "CORRECT"

    def test_03_successful_feedback_review_update(self):
        """
        Test 3: Successful feedback review/update operation in Supabase and local store.
        """
        mock_client = MagicMock()
        mock_client.table.return_value.update.return_value.eq.return_value.execute.return_value = MagicMock()

        with patch("backend.services.supabase_service.SupabaseService.get_client", return_value=mock_client):
            with patch("backend.core.database._use_supabase", True):
                ok = verify_feedback(
                    feedback_id="fb_test_review_03",
                    verification_status="VERIFIED",
                    verifier_notes="Detailed forensic check confirmed real camera sensor signature.",
                    verified_by="Senior Examiner",
                    verified_label="REAL"
                )
                assert ok is True
                mock_client.table.assert_called_with("analysis_feedback")

    def test_04_missing_table_database_error_handling(self):
        """
        Test 4: Missing table / schema error (PGRST205) simulation.
        Asserts that DatabaseService handles the error gracefully, returns False,
        and does not raise an unhandled exception.
        """
        mock_client = MagicMock()
        mock_client.table.return_value.upsert.side_effect = Exception("PGRST205: Could not find the table 'public.analysis_feedback' in the schema cache.")

        with patch("backend.services.supabase_service.SupabaseService.get_client", return_value=mock_client):
            success = DatabaseService.save_analysis_feedback({"id": "fb_err_04", "analysis_id": "an_err_04"})
            assert success is False

    def test_05_supabase_unavailable_network_error(self, client):
        """
        Test 5: Supabase completely unavailable (network timeout/connection error).
        Asserts fallback to local storage and appropriate API response.
        """
        analysis_id = f"an_test_unavailable_05_{uuid.uuid4().hex[:6]}"
        _create_mock_canonical_analysis(analysis_id)

        with patch("backend.services.database_service.DatabaseService.save_analysis_feedback", return_value=False):
            with patch("backend.core.database._use_supabase", True):
                res = client.post(f"/api/analysis/{analysis_id}/feedback", json={
                    "feedback_type": "INCORRECT",
                    "user_correction": "REAL",
                    "user_comment": "Testing network offline fallback"
                })
                assert res.status_code == 201
                data = res.get_json()
                assert data["status"] == "success"
                assert data["persistence"] == "local_fallback"
                assert data["storage"] == "local_fallback"
                assert data["persisted_in_supabase"] is False
                assert "local fallback storage" in data["message"]

    def test_06_local_fallback_preservation_and_tagging(self):
        """
        Test 6: Local fallback preservation and explicit tagging.
        Confirms local file has persisted_in_supabase=False, storage_tier='local_fallback',
        and sync_pending=True when Supabase fails.
        """
        fb_id = f"fb_local_tag_{uuid.uuid4().hex[:8]}"
        fb_record = {
            "id": fb_id,
            "analysis_id": "an_test_06",
            "feedback_type": "CORRECT",
            "original_prediction": "REAL"
        }

        with patch("backend.services.database_service.DatabaseService.save_analysis_feedback", return_value=False):
            with patch("backend.core.database._use_supabase", True):
                res = save_analysis_feedback(fb_record)
                assert bool(res) is True  # Overall saved via local fallback
                assert res.persisted_in_supabase is False
                assert res.storage_tier == "local_fallback"

                # Check on disk
                backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                local_path = os.path.join(backend_dir, "reports", "feedback", f"feedback_{fb_id}.json")
                assert os.path.exists(local_path)
                with open(local_path, "r", encoding="utf-8") as f:
                    saved_json = json.load(f)
                assert saved_json["persisted_in_supabase"] is False
                assert saved_json["storage_tier"] == "local_fallback"
                assert saved_json["sync_pending"] is True

    def test_07_user_ownership_and_auth_token_binding(self, client):
        """
        Test 7: Authenticated user ownership via Bearer token verification.
        Confirms user_id is securely extracted from token claims.
        """
        analysis_id = f"an_test_auth_07_{uuid.uuid4().hex[:6]}"
        _create_mock_canonical_analysis(analysis_id, user_id="auth-uuid-9999-secure-owner")

        mock_payload = {
            "sub": "auth-uuid-9999-secure-owner",
            "role": "authenticated",
            "exp": 9999999999
        }

        with patch("backend.utils.auth.verify_token", return_value=(True, mock_payload, None)):
            with patch("backend.services.database_service.DatabaseService.save_analysis_feedback", return_value=True):
                with patch("backend.core.database._use_supabase", True):
                    headers = {"Authorization": "Bearer mock.jwt.token"}
                    res = client.post(
                        f"/api/analysis/{analysis_id}/feedback",
                        headers=headers,
                        json={
                            "feedback_type": "INCORRECT",
                            "user_correction": "REAL",
                            "user_comment": "Submitted with authenticated JWT"
                        }
                    )
                    assert res.status_code == 201
                    data = res.get_json()
                    assert data["feedback"]["user_id"] == "auth-uuid-9999-secure-owner"
                    assert data["persistence"] == "supabase"
                    assert data["persisted_in_supabase"] is True

    def test_08_duplicate_submission_handling_and_idempotency(self, client):
        """
        Test 8: Duplicate submission prevention and idempotency.
        Submitting identical feedback twice returns existing record without creating duplicates.
        """
        analysis_id = f"an_test_dup_{uuid.uuid4().hex[:6]}"
        _create_mock_canonical_analysis(analysis_id)

        payload = {
            "feedback_type": "INCORRECT",
            "user_correction": "REAL",
            "user_comment": "Double click test identical payload"
        }

        with patch("backend.services.database_service.DatabaseService.save_analysis_feedback", return_value=True):
            # First submission -> 201 Created
            res1 = client.post(f"/api/analysis/{analysis_id}/feedback", json=payload)
            assert res1.status_code == 201
            fb1_id = res1.get_json()["feedback"]["id"]

            # Second identical submission -> 201 Created with duplicate=True and same ID
            res2 = client.post(f"/api/analysis/{analysis_id}/feedback", json=payload)
            assert res2.status_code == 201
            data2 = res2.get_json()
            assert data2["duplicate"] is True
            assert data2["feedback"]["id"] == fb1_id

    def test_09_accurate_api_status_codes_and_payloads(self, client):
        """
        Test 9: Accurate API status codes and payloads for all persistence states.
        """
        # Case A: Missing analysis -> 404
        res_404 = client.post("/api/analysis/nonexistent_id_9999/feedback", json={"feedback_type": "CORRECT"})
        assert res_404.status_code == 404

        # Case B: Invalid feedback type -> 400
        analysis_id = f"an_test_status_09_{uuid.uuid4().hex[:6]}"
        _create_mock_canonical_analysis(analysis_id)
        res_400 = client.post(f"/api/analysis/{analysis_id}/feedback", json={"feedback_type": "INVALID_TYPE"})
        assert res_400.status_code == 400

        # Case C: Supabase success -> 201 with persistence: supabase
        with patch("backend.services.database_service.DatabaseService.save_analysis_feedback", return_value=True):
            with patch("backend.core.database._use_supabase", True):
                res_201_cloud = client.post(f"/api/analysis/{analysis_id}/feedback", json={"feedback_type": "CORRECT"})
                assert res_201_cloud.status_code == 201
                assert res_201_cloud.get_json()["persistence"] == "supabase"

        # Case D: Both Supabase and local store fail -> 500
        analysis_id_500 = "an_test_status_09_fail"
        _create_mock_canonical_analysis(analysis_id_500)
        with patch("backend.core.database.save_analysis_feedback", return_value=FeedbackPersistenceResult(
            success=False,
            storage_tier="failed",
            persisted_in_supabase=False,
            feedback={},
            error="Simulated total disk and network write failure"
        )):
            res_500 = client.post(f"/api/analysis/{analysis_id_500}/feedback", json={"feedback_type": "CORRECT"})
            assert res_500.status_code == 500
            assert res_500.get_json()["persistence"] == "failed"

    def test_10_persistence_after_backend_restart_simulation(self):
        """
        Test 10: Persistence after backend restart.
        Ensures local fallback items retain their exact status across simulated process restarts.
        """
        fb_id = f"fb_restart_{uuid.uuid4().hex[:8]}"
        analysis_id = f"an_restart_{uuid.uuid4().hex[:8]}"
        record = {
            "id": fb_id,
            "analysis_id": analysis_id,
            "feedback_type": "INCORRECT",
            "user_correction": "REAL",
            "original_prediction": "FAKE",
            "status": "PENDING",
            "created_at": "2026-11-04T15:30:00Z"
        }

        # Save to local fallback with Supabase offline
        with patch("backend.services.database_service.DatabaseService.save_analysis_feedback", return_value=False):
            with patch("backend.core.database._use_supabase", True):
                save_analysis_feedback(record)

        # Simulate backend restart by querying with fresh function call
        with patch("backend.services.database_service.DatabaseService.get_analysis_feedback", return_value=None):
            reloaded = get_analysis_feedback(analysis_id)
            assert reloaded is not None
            assert reloaded["id"] == fb_id
            assert reloaded["storage_tier"] == "local_fallback"
            assert reloaded["persisted_in_supabase"] is False
