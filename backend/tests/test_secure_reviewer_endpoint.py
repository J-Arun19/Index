import os
import json
import time
import uuid
import threading
import pytest
import jwt
from unittest.mock import patch, MagicMock
from backend.app import create_app
from backend.core.database import (
    save_analysis_feedback,
    get_feedback_by_id,
    mark_feedback_used_for_training,
    record_feedback_audit_intent,
    record_feedback_audit_outcome
)
from backend.evaluation.model_evaluator import DatasetCurator

TEST_JWT_SECRET = "satya-test-secret-key-32-bytes-long-secure-key-123"


@pytest.fixture(autouse=True)
def setup_test_jwt_env():
    """Configures explicit cryptographic keys for the test session."""
    old_secret = os.environ.get("SUPABASE_JWT_SECRET")
    old_aud = os.environ.get("SUPABASE_JWT_AUDIENCE")
    old_iss = os.environ.get("SUPABASE_JWT_ISSUER")

    os.environ["SUPABASE_JWT_SECRET"] = TEST_JWT_SECRET
    os.environ["SUPABASE_JWT_AUDIENCE"] = "authenticated"
    os.environ.pop("SUPABASE_JWT_ISSUER", None)

    yield

    if old_secret is not None:
        os.environ["SUPABASE_JWT_SECRET"] = old_secret
    else:
        os.environ.pop("SUPABASE_JWT_SECRET", None)

    if old_aud is not None:
        os.environ["SUPABASE_JWT_AUDIENCE"] = old_aud
    else:
        os.environ.pop("SUPABASE_JWT_AUDIENCE", None)

    if old_iss is not None:
        os.environ["SUPABASE_JWT_ISSUER"] = old_iss
    else:
        os.environ.pop("SUPABASE_JWT_ISSUER", None)


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def create_mock_jwt(
    sub: str,
    email: str = "test@example.com",
    role: str = "authenticated",
    app_metadata: dict = None,
    user_metadata: dict = None,
    expires_in: int = 3600,
    key: str = TEST_JWT_SECRET,
    algorithm: str = "HS256",
    aud: str = "authenticated",
    iss: str = None
) -> str:
    """Creates a real cryptographically signed JWT for test verification."""
    payload = {
        "sub": sub,
        "email": email,
        "role": role,
        "aud": aud,
        "exp": int(time.time()) + expires_in,
        "iat": int(time.time()),
        "app_metadata": app_metadata if app_metadata is not None else {},
        "user_metadata": user_metadata if user_metadata is not None else {}
    }
    if iss is not None:
        payload["iss"] = iss
    return jwt.encode(payload, key, algorithm=algorithm)


def _setup_test_feedback(feedback_id: str, analysis_id: str, user_id: str = "citizen_submitter_101", status: str = "PENDING"):
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    reports_dir = os.path.join(backend_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    canonical_path = os.path.join(reports_dir, f"analysis_{analysis_id}.json")

    with open(canonical_path, "w", encoding="utf-8") as f:
        json.dump({
            "id": analysis_id,
            "prediction": "FAKE",
            "confidence": 92.5,
            "user_id": user_id
        }, f, indent=2)

    fb_dict = {
        "id": feedback_id,
        "analysis_id": analysis_id,
        "feedback_type": "INCORRECT",
        "original_prediction": "FAKE",
        "user_id": user_id,
        "user_correction": "REAL",
        "user_comment": "User claims this photo is authentic.",
        "confidence": 92.5,
        "media_reference": f"media_{analysis_id}.jpg",
        "status": status,
        "verification_status": status,
        "eligible_for_training": False
    }
    fb_result = save_analysis_feedback(fb_dict)
    fb = fb_result.feedback
    fb["id"] = feedback_id
    fb["status"] = status
    fb["verification_status"] = status
    fb["user_id"] = user_id
    fb["media_reference"] = f"media_{analysis_id}.jpg"
    fb["eligible_for_training"] = False

    # Persist directly with custom feedback_id to disk
    fdir = os.path.join(reports_dir, "feedback")
    os.makedirs(fdir, exist_ok=True)
    fpath = os.path.join(fdir, f"feedback_{feedback_id}.json")
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(fb, f, indent=2)

    return fb


class TestSecureReviewerEndpointHardened:
    """
    Automated Test Suite for SatyaDrishti Phase 2.2: Critical Authentication and Feedback Integrity Hardening.
    Covers real cryptographic JWT validation, reviewer authorization, training eligibility separation, and audit reliability.
    """

    # ==========================================
    # 1. JWT CRYPTOGRAPHIC VALIDATION TESTS
    # ==========================================

    def test_01_missing_authorization_header(self, client):
        """Missing Authorization header -> 401"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}")

        res = client.post(f"/api/analysis/feedback/{fb_id}/review", json={
            "status": "VERIFIED",
            "verified_label": "FAKE"
        })
        assert res.status_code == 401
        data = res.get_json()
        assert data["status"] == "error"
        assert "Authentication required" in data["error"]

    def test_02_invalid_cryptographic_signature_rejected(self, client):
        """Forged JWT with wrong signature key is cryptographically rejected -> 401"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}")

        # Signed with attacker's bogus key
        forged_token = create_mock_jwt(
            sub="usr_forged_reviewer",
            email="forged@attacker.com",
            app_metadata={"role": "reviewer"},
            key="attacker-arbitrary-untrusted-key"
        )
        res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {forged_token}"},
            json={"status": "VERIFIED", "verified_label": "FAKE"}
        )
        assert res.status_code == 401
        assert "signature" in res.get_json()["error"].lower()

    def test_03_expired_jwt_rejected(self, client):
        """Expired JWT is rejected -> 401"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}")

        expired_token = create_mock_jwt(
            sub="usr_rev_expired",
            email="expired@satyadrishti.gov.in",
            app_metadata={"role": "reviewer"},
            expires_in=-3600
        )
        res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {expired_token}"},
            json={"status": "VERIFIED", "verified_label": "FAKE"}
        )
        assert res.status_code == 401
        assert "expired" in res.get_json()["error"].lower()

    def test_04_wrong_audience_rejected(self, client):
        """Token with incorrect audience claim -> 401"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}")

        wrong_aud_token = create_mock_jwt(
            sub="usr_rev_aud",
            email="reviewer@satyadrishti.gov.in",
            app_metadata={"role": "reviewer"},
            aud="wrong_client_audience"
        )
        res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {wrong_aud_token}"},
            json={"status": "VERIFIED", "verified_label": "FAKE"}
        )
        assert res.status_code == 401
        assert "audience" in res.get_json()["error"].lower()

    def test_05_wrong_issuer_rejected(self, client):
        """Token with incorrect issuer claim when issuer is enforced -> 401"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}")

        os.environ["SUPABASE_JWT_ISSUER"] = "https://legitimate.supabase.co/auth/v1"
        try:
            wrong_iss_token = create_mock_jwt(
                sub="usr_rev_iss",
                email="reviewer@satyadrishti.gov.in",
                app_metadata={"role": "reviewer"},
                iss="https://impostor.attacker.co/auth/v1"
            )
            res = client.post(
                f"/api/analysis/feedback/{fb_id}/review",
                headers={"Authorization": f"Bearer {wrong_iss_token}"},
                json={"status": "VERIFIED", "verified_label": "FAKE"}
            )
            assert res.status_code == 401
            assert "issuer" in res.get_json()["error"].lower()
        finally:
            os.environ.pop("SUPABASE_JWT_ISSUER", None)

    def test_06_unsupported_signing_algorithm_none_rejected(self, client):
        """Token signed with prohibited 'none' algorithm is rejected -> 401"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}")

        unsigned_token = jwt.encode(
            {"sub": "usr_hacker", "role": "authenticated", "app_metadata": {"role": "admin"}},
            key="",
            algorithm="none"
        )
        res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {unsigned_token}"},
            json={"status": "VERIFIED", "verified_label": "FAKE"}
        )
        assert res.status_code == 401
        assert "algorithm" in res.get_json()["error"].lower() or "prohibited" in res.get_json()["error"].lower()

    def test_07_missing_verification_key_and_remote_failure_rejects(self, client):
        """When local secret is missing and remote Supabase Auth fails, token is rejected (no unverified bypass) -> 401"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}")

        os.environ.pop("SUPABASE_JWT_SECRET", None)
        valid_looking_token = create_mock_jwt(
            sub="usr_rev_unverifiable",
            email="reviewer@satyadrishti.gov.in",
            app_metadata={"role": "reviewer"}
        )
        with patch("backend.services.supabase_service.SupabaseService.get_client", side_effect=Exception("Network down")):
            res = client.post(
                f"/api/analysis/feedback/{fb_id}/review",
                headers={"Authorization": f"Bearer {valid_looking_token}"},
                json={"status": "VERIFIED", "verified_label": "FAKE"}
            )
            assert res.status_code == 401
            assert "unable to verify" in res.get_json()["error"].lower()

    # ==========================================
    # 2. REVIEWER ROLE & AUTHORIZATION TESTS
    # ==========================================

    def test_08_service_role_token_strictly_prohibited_from_reviewing(self, client):
        """Machine service_role token cannot perform human reviewer actions -> 403"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}")

        service_role_token = create_mock_jwt(
            sub="service_role_backend_daemon",
            email="service_role@supabase.internal",
            role="service_role"
        )
        res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {service_role_token}"},
            json={"status": "VERIFIED", "verified_label": "FAKE"}
        )
        assert res.status_code == 403
        data = res.get_json()
        assert "service_role" in data["error"].lower() or "forbidden" in data["error"].lower()

    def test_09_authenticated_ordinary_user_denied(self, client):
        """Authenticated ordinary user without reviewer role is denied -> 403"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}")

        citizen_token = create_mock_jwt(
            sub="usr_regular_citizen_100",
            email="citizen@example.com",
            app_metadata={"role": "citizen"}
        )
        res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {citizen_token}"},
            json={"status": "VERIFIED", "verified_label": "FAKE"}
        )
        assert res.status_code == 403
        assert "reviewer privileges" in res.get_json()["error"].lower()

    def test_10_user_metadata_privilege_escalation_denied(self, client):
        """Role claimed in user_metadata only is rejected as privilege escalation -> 403"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}")

        hacker_token = create_mock_jwt(
            sub="usr_hacker_999",
            email="attacker@external.com",
            app_metadata={},
            user_metadata={"role": "admin"}  # Spoofed in user_metadata
        )
        res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {hacker_token}"},
            json={"status": "VERIFIED", "verified_label": "FAKE"}
        )
        assert res.status_code == 403
        assert "Forbidden" in res.get_json()["error"]

    def test_11_self_review_attempt_prohibited(self, client):
        """Reviewer cannot review or audit feedback they submitted -> 403"""
        shared_user_id = f"examiner_sub_{uuid.uuid4().hex[:6]}"
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}", user_id=shared_user_id)

        self_reviewer_token = create_mock_jwt(
            sub=shared_user_id,
            email="self.reviewer@satyadrishti.gov.in",
            app_metadata={"role": "reviewer"}
        )
        res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {self_reviewer_token}"},
            json={"status": "VERIFIED", "verified_label": "FAKE"}
        )
        assert res.status_code == 403
        assert "Self-review prohibited" in res.get_json()["error"]

    def test_12_body_supplied_verified_by_is_ignored(self, client):
        """verified_by in request body is ignored; identity derived strictly from verified JWT"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}", user_id="citizen_user_57")

        real_reviewer_email = "trustworthy.agent@satyadrishti.gov.in"
        reviewer_token = create_mock_jwt(
            sub="usr_trustworthy_agent_12",
            email=real_reviewer_email,
            app_metadata={"role": "admin"}
        )
        res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {reviewer_token}"},
            json={
                "status": "VERIFIED",
                "verified_label": "REAL",
                "verified_by": "Falsified Body Name",
                "verifier_notes": "Attempting to overwrite audit identity."
            }
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["verified_by"] == real_reviewer_email
        updated_fb = get_feedback_by_id(fb_id)
        assert updated_fb["verified_by"] == real_reviewer_email
        assert "Falsified" not in updated_fb["verified_by"]

    # ====================================================
    # 3. TRAINING ELIGIBILITY SEPARATION TESTS (PHASE C)
    # ====================================================

    def test_13_reviewer_verification_leaves_eligibility_strictly_false(self, client):
        """Reviewer verification confirms label, but strictly leaves eligible_for_training=False"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}", user_id="citizen_user_55")

        reviewer_email = "forensic.lead@satyadrishti.gov.in"
        reviewer_token = create_mock_jwt(
            sub="usr_forensic_lead_77",
            email=reviewer_email,
            app_metadata={"role": "forensic_reviewer"}
        )
        res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {reviewer_token}"},
            json={
                "status": "VERIFIED",
                "verified_label": "FAKE",
                "verifier_notes": "Forensic frequency spectrogram reveals GAN boundary artifacts."
            }
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["review_status"] == "VERIFIED"
        assert data["verified_label"] == "FAKE"
        # STRICT REQUIREMENT: Reviewer verification must leave eligible_for_training=False
        assert data["eligible_for_training"] is False

        updated_fb = get_feedback_by_id(fb_id)
        assert updated_fb["status"] == "VERIFIED"
        assert updated_fb["verified_label"] == "FAKE"
        assert updated_fb["eligible_for_training"] is False

    def test_14_reviewer_rejection_leaves_eligibility_false(self, client):
        """Reviewer rejection marks record REJECTED and leaves eligible_for_training=False"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}", user_id="citizen_user_56")

        reviewer_token = create_mock_jwt(
            sub="usr_senior_auditor_88",
            email="senior.auditor@satyadrishti.gov.in",
            app_metadata={"role": "reviewer"}
        )
        res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {reviewer_token}"},
            json={
                "status": "REJECTED",
                "verifier_notes": "Dispute rejected: compression artifact, not deepfake."
            }
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["review_status"] == "REJECTED"
        assert data["eligible_for_training"] is False

        updated_fb = get_feedback_by_id(fb_id)
        assert updated_fb["status"] == "REJECTED"
        assert updated_fb["eligible_for_training"] is False

    def test_15_only_independent_curation_workflow_certifies_training_eligibility(self, client):
        """Only the independent DatasetCurator validation workflow can mark records eligible_for_training=True"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}", user_id="citizen_user_80")

        reviewer_token = create_mock_jwt(
            sub="usr_curator_tester",
            email="curator.tester@satyadrishti.gov.in",
            app_metadata={"role": "forensic_reviewer"}
        )
        # 1. Human reviewer verifies label
        client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {reviewer_token}"},
            json={"status": "VERIFIED", "verified_label": "REAL", "verifier_notes": "Valid genuine photo."}
        )
        record_after_review = get_feedback_by_id(fb_id)
        assert record_after_review["eligible_for_training"] is False

        # 2. Independent Dataset Validation Workflow inspects and certifies candidate
        cert_result = DatasetCurator.validate_and_certify_candidates()
        assert fb_id in cert_result["certified_ids"]

        record_after_certification = get_feedback_by_id(fb_id)
        assert record_after_certification["eligible_for_training"] is True

    # ==========================================
    # 4. AUDIT TRAIL LOGGING TESTS (PHASE D)
    # ==========================================

    def test_16_audit_intent_and_outcome_logged_safely(self, client):
        """Audit trail records both REVIEW_INTENT and REVIEW_OUTCOME with safe file locking"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}", user_id="citizen_user_61")

        reviewer_sub = f"usr_audited_{uuid.uuid4().hex[:6]}"
        reviewer_email = f"audited.{reviewer_sub}@satyadrishti.gov.in"
        reviewer_token = create_mock_jwt(
            sub=reviewer_sub,
            email=reviewer_email,
            app_metadata={"role": "reviewer"}
        )
        notes = "Audit test notes confirming edge disturbance."
        res = client.post(
            f"/api/analysis/feedback/{fb_id}/review",
            headers={"Authorization": f"Bearer {reviewer_token}"},
            json={
                "status": "VERIFIED",
                "verified_label": "REAL",
                "verifier_notes": notes
            }
        )
        assert res.status_code == 200
        assert res.get_json()["audit_status"] == "AUDITED"

        backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        audit_file = os.path.join(backend_dir, "reports", "feedback_audit.jsonl")
        assert os.path.exists(audit_file)

        intent_entry = None
        outcome_entry = None
        with open(audit_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        entry = json.loads(line.strip())
                        if entry.get("feedback_id") == fb_id:
                            if entry.get("event_type") == "REVIEW_INTENT":
                                intent_entry = entry
                            elif entry.get("event_type") == "REVIEW_OUTCOME":
                                outcome_entry = entry
                    except Exception:
                        pass

        assert intent_entry is not None, "Missing REVIEW_INTENT entry"
        assert intent_entry["reviewer_user_id"] == reviewer_sub
        assert intent_entry["intended_action"] == "VERIFIED"

        assert outcome_entry is not None, "Missing REVIEW_OUTCOME entry"
        assert outcome_entry["reviewer_user_id"] == reviewer_sub
        assert outcome_entry["action"] == "VERIFIED"
        assert outcome_entry["success"] is True

    def test_17_audit_intent_failure_blocks_review_operation(self, client):
        """If writing the audit intent fails, the review operation is aborted (fail-closed) -> 500"""
        fb_id = f"test_fb_{uuid.uuid4().hex[:8]}"
        _setup_test_feedback(fb_id, f"test_case_{uuid.uuid4().hex[:6]}", user_id="citizen_user_62")

        reviewer_token = create_mock_jwt(
            sub="usr_intent_fail_test",
            email="intent.fail@satyadrishti.gov.in",
            app_metadata={"role": "reviewer"}
        )
        with patch("backend.api.analysis.record_feedback_audit_intent", return_value=False):
            res = client.post(
                f"/api/analysis/feedback/{fb_id}/review",
                headers={"Authorization": f"Bearer {reviewer_token}"},
                json={"status": "VERIFIED", "verified_label": "FAKE", "verifier_notes": "Should fail"}
            )
            assert res.status_code == 500
            assert "audit logging failure" in res.get_json()["error"].lower()

            # Record must remain PENDING because review was aborted
            unchanged_record = get_feedback_by_id(fb_id)
            assert unchanged_record["status"] == "PENDING"

    def test_18_concurrent_audit_writes_do_not_corrupt_jsonl(self):
        """Simultaneous concurrent audit log writes with file locking produce valid, non-corrupted lines"""
        backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        reports_dir = os.path.join(backend_dir, "reports")
        os.makedirs(reports_dir, exist_ok=True)
        test_audit_file = os.path.join(reports_dir, "feedback_audit.jsonl")

        errors = []

        def worker(thread_idx: int):
            for i in range(10):
                fb_id = f"concurrent_fb_{thread_idx}_{i}"
                ok1 = record_feedback_audit_intent(
                    feedback_id=fb_id,
                    reviewer_user_id=f"reviewer_{thread_idx}",
                    reviewer_email=f"reviewer_{thread_idx}@example.com",
                    intended_action="VERIFIED",
                    intended_label="FAKE",
                    previous_status="PENDING",
                    verifier_notes=f"Concurrent thread write {thread_idx}-{i}"
                )
                ok2 = record_feedback_audit_outcome(
                    feedback_id=fb_id,
                    reviewer_user_id=f"reviewer_{thread_idx}",
                    reviewer_email=f"reviewer_{thread_idx}@example.com",
                    action="VERIFIED",
                    verified_label="FAKE",
                    previous_status="PENDING",
                    verifier_notes=f"Concurrent thread write {thread_idx}-{i}",
                    success=True
                )
                if not (ok1 and ok2):
                    errors.append(f"Thread {thread_idx} write failed at iteration {i}")

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Concurrent audit write errors: {errors}"

        # Verify every line in the file parses as valid JSON
        with open(test_audit_file, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if line.strip():
                    try:
                        json.loads(line.strip())
                    except Exception as e:
                        pytest.fail(f"Corrupted JSONL line at line {line_no}: {line.strip()} ({e})")
