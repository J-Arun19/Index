"""
SatyaDrishti -- Feedback Governance and Role-Based Access Control (RBAC) Test Suite
Verifies strict security boundaries between Ordinary Users, Analysts, and Administrators:
1. Ordinary users are blocked (403) from accessing audit ledgers, queue, review, dataset curation,
   retraining, evaluation, promotion, rollback, and other users' private feedback records.
2. Analysts are granted access to queue inspection and case determination, but blocked (403) from
   admin-only operations (curation, retraining, promotion, rollback).
3. Administrators have full access to review, dataset curation, candidate training, evaluation, and promotion.
4. Unauthenticated requests return 401.
5. Malformed/expired JWTs return 401.
6. Privilege escalation attempts via client-editable user_metadata are strictly rejected.
"""

import os
import time
import json
import unittest
from unittest.mock import patch, MagicMock
import jwt
from flask import Flask, jsonify

from backend.config import Config
from backend.api.analysis import analysis_bp
from backend.api.auth import auth_bp
from backend.utils.auth import (
    verify_token,
    get_user_role,
    is_authorized_admin,
    is_authorized_analyst_or_admin,
)

JWT_SECRET = "test-rbac-secret-key-32-bytes-long!!"


def make_token(sub: str, role: str = "authenticated", app_metadata: dict = None, user_metadata: dict = None, email: str = "user@example.com", expires_in: int = 3600):
    payload = {
        "sub": sub,
        "email": email,
        "role": role,
        "aud": "authenticated",
        "exp": int(time.time()) + expires_in,
        "iat": int(time.time()),
        "app_metadata": app_metadata or {},
        "user_metadata": user_metadata or {}
    }
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")


class TestFeedbackGovernanceRBAC(unittest.TestCase):
    def setUp(self):
        self.old_jwt_secret = os.environ.get("SUPABASE_JWT_SECRET")
        self.old_jwt_aud = os.environ.get("SUPABASE_JWT_AUDIENCE")
        os.environ["SUPABASE_JWT_SECRET"] = JWT_SECRET
        os.environ["SUPABASE_JWT_AUDIENCE"] = "authenticated"

        self.app = Flask(__name__)
        self.app.config["TESTING"] = True
        self.app.config["UPLOAD_FOLDER"] = Config.UPLOAD_FOLDER
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        self.app.register_blueprint(analysis_bp, url_prefix="/api")
        self.app.register_blueprint(auth_bp, url_prefix="/api/auth")

        self.client = self.app.test_client()

        # Tokens
        self.user_token = make_token("usr_charlie", email="charlie@example.com") # Ordinary User
        self.other_user_token = make_token("usr_bob", email="bob@example.com")   # Another Ordinary User
        self.analyst_token = make_token(
            "usr_analyst_1",
            email="analyst@example.com",
            app_metadata={"role": "analyst"}
        )
        self.admin_token = make_token(
            "usr_admin_1",
            email="admin@example.com",
            app_metadata={"role": "admin"}
        )
        self.attacker_escalation_token = make_token(
            "usr_mallory",
            email="mallory@example.com",
            app_metadata={}, # No server claim
            user_metadata={"role": "admin"} # Attempted client escalation
        )

    def tearDown(self):
        if self.old_jwt_secret:
            os.environ["SUPABASE_JWT_SECRET"] = self.old_jwt_secret
        else:
            os.environ.pop("SUPABASE_JWT_SECRET", None)
        if self.old_jwt_aud:
            os.environ["SUPABASE_JWT_AUDIENCE"] = self.old_jwt_aud
        else:
            os.environ.pop("SUPABASE_JWT_AUDIENCE", None)

    # =========================================================================
    # 1. Unauthenticated Requests Return 401
    # =========================================================================
    def test_01_unauthenticated_requests_denied(self):
        # Feedback queue without token -> 401
        res = self.client.get("/api/analysis/feedback/queue")
        self.assertEqual(res.status_code, 401)

        # Review endpoint without token -> 401
        res = self.client.post("/api/analysis/feedback/fb_123/review", json={})
        self.assertEqual(res.status_code, 401)

        # Dataset curate without token -> 401
        res = self.client.post("/api/analysis/feedback/dataset/curate", json={})
        self.assertEqual(res.status_code, 401)

        # Retrain without token -> 401
        res = self.client.post("/api/models/retrain", json={})
        self.assertEqual(res.status_code, 401)

        # Model evaluate without token -> 401
        res = self.client.post("/api/models/candidate/evaluate", json={})
        self.assertEqual(res.status_code, 401)

        # Model promote without token -> 401
        res = self.client.post("/api/models/candidate/promote", json={})
        self.assertEqual(res.status_code, 401)

        # Model rollback without token -> 401
        res = self.client.post("/api/models/rollback", json={})
        self.assertEqual(res.status_code, 401)

        # Model registry without token -> 401
        res = self.client.get("/api/models/registry")
        self.assertEqual(res.status_code, 401)

    # =========================================================================
    # 2. Expired and Invalid Tokens Return 401
    # =========================================================================
    def test_02_invalid_and_expired_tokens_denied(self):
        expired = make_token("usr_charlie", expires_in=-10)
        res = self.client.get(
            "/api/analysis/feedback/queue",
            headers={"Authorization": f"Bearer {expired}"}
        )
        self.assertEqual(res.status_code, 401)
        self.assertIn("expired", res.get_json().get("error", "").lower())

        res_garbage = self.client.get(
            "/api/analysis/feedback/queue",
            headers={"Authorization": "Bearer BAD_HEADER.NOT_A_JWT.SIGNATURE"}
        )
        self.assertEqual(res_garbage.status_code, 401)

    # =========================================================================
    # 3. Ordinary User Blocked (403) from Governance & Administrative Controls
    # =========================================================================
    def test_03_ordinary_user_blocked_from_feedback_queue(self):
        res = self.client.get(
            "/api/analysis/feedback/queue",
            headers={"Authorization": f"Bearer {self.user_token}"}
        )
        self.assertEqual(res.status_code, 403)
        self.assertIn("privileges", res.get_json().get("error", "").lower())

    @patch("backend.core.database.get_feedback_by_id")
    def test_04_ordinary_user_blocked_from_reviewing_cases(self, mock_get_fb):
        mock_get_fb.return_value = {"id": "fb_123", "user_id": "usr_someone_else", "status": "PENDING"}
        res = self.client.post(
            "/api/analysis/feedback/fb_123/review",
            headers={"Authorization": f"Bearer {self.user_token}"},
            json={"status": "VERIFIED", "verified_label": "REAL"}
        )
        self.assertEqual(res.status_code, 403)

    def test_05_ordinary_user_blocked_from_dataset_curation(self):
        res = self.client.post(
            "/api/analysis/feedback/dataset/curate",
            headers={"Authorization": f"Bearer {self.user_token}"},
            json={"dataset_version": "v_test"}
        )
        self.assertEqual(res.status_code, 403)
        self.assertIn("administrator privileges", res.get_json().get("error", "").lower())

    def test_06_ordinary_user_blocked_from_model_retraining(self):
        res = self.client.post(
            "/api/models/retrain",
            headers={"Authorization": f"Bearer {self.user_token}"},
            json={"candidate_version": "v_cand"}
        )
        self.assertEqual(res.status_code, 403)

    def test_07_ordinary_user_blocked_from_candidate_evaluation(self):
        res = self.client.post(
            "/api/models/candidate/evaluate",
            headers={"Authorization": f"Bearer {self.user_token}"},
            json={"candidate_version": "v_cand"}
        )
        self.assertEqual(res.status_code, 403)

    def test_08_ordinary_user_blocked_from_model_promotion(self):
        res = self.client.post(
            "/api/models/candidate/promote",
            headers={"Authorization": f"Bearer {self.user_token}"},
            json={"candidate_version": "v_cand"}
        )
        self.assertEqual(res.status_code, 403)

    def test_09_ordinary_user_blocked_from_model_rollback(self):
        res = self.client.post(
            "/api/models/rollback",
            headers={"Authorization": f"Bearer {self.user_token}"},
            json={"reason": "test"}
        )
        self.assertEqual(res.status_code, 403)

    def test_10_ordinary_user_blocked_from_model_registry(self):
        res = self.client.get(
            "/api/models/registry",
            headers={"Authorization": f"Bearer {self.user_token}"}
        )
        self.assertEqual(res.status_code, 403)

    # =========================================================================
    # 4. Cross-User Privacy: User Cannot View Other User's Feedback
    # =========================================================================
    @patch("backend.core.database.get_analysis_feedback")
    @patch("backend.core.database.get_analysis_by_id")
    def test_11_user_b_cannot_view_user_a_feedback(self, mock_get_analysis, mock_get_fb):
        mock_get_analysis.return_value = {"id": "an_alice", "user_id": "usr_alice", "prediction": "REAL"}
        mock_get_fb.return_value = {
            "id": "fb_alice_1",
            "analysis_id": "an_alice",
            "user_id": "usr_alice",
            "user_comment": "Private sensitive observation"
        }

        # Charlie tries to read Alice's feedback -> 403 Forbidden
        res = self.client.get(
            "/api/analysis/an_alice/feedback",
            headers={"Authorization": f"Bearer {self.user_token}"} # usr_charlie
        )
        self.assertEqual(res.status_code, 403)
        self.assertIn("not authorized to view feedback", res.get_json().get("error", ""))

    @patch("backend.core.database.get_analysis_feedback")
    @patch("backend.core.database.get_analysis_by_id")
    def test_12_user_can_view_own_feedback(self, mock_get_analysis, mock_get_fb):
        mock_get_analysis.return_value = {"id": "an_charlie", "user_id": "usr_charlie", "prediction": "REAL"}
        mock_get_fb.return_value = {
            "id": "fb_charlie_1",
            "analysis_id": "an_charlie",
            "user_id": "usr_charlie",
            "user_comment": "My own observation"
        }

        res = self.client.get(
            "/api/analysis/an_charlie/feedback",
            headers={"Authorization": f"Bearer {self.user_token}"} # usr_charlie
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["feedback"]["id"], "fb_charlie_1")

    # =========================================================================
    # 5. Privilege Escalation Defense: Client user_metadata role is Rejected
    # =========================================================================
    def test_13_user_metadata_privilege_escalation_rejected(self):
        # Mallory attempts to claim role='admin' in user_metadata
        res = self.client.post(
            "/api/analysis/feedback/dataset/curate",
            headers={"Authorization": f"Bearer {self.attacker_escalation_token}"},
            json={"dataset_version": "v_exploit"}
        )
        self.assertEqual(res.status_code, 403)
        self.assertIn("administrator privileges", res.get_json().get("error", "").lower())

    # =========================================================================
    # 6. Analyst Permissions: Can Review, Cannot Curation/Retrain/Promote
    # =========================================================================
    @patch("backend.core.database.get_feedback_queue")
    def test_14_analyst_can_access_queue(self, mock_get_queue):
        mock_get_queue.return_value = [{"id": "fb_1", "status": "PENDING"}]
        res = self.client.get(
            "/api/analysis/feedback/queue",
            headers={"Authorization": f"Bearer {self.analyst_token}"}
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["count"], 1)

    @patch("backend.core.database.get_feedback_by_id")
    @patch("backend.core.database.verify_feedback")
    def test_15_analyst_can_review_case(self, mock_verify, mock_get_fb):
        mock_get_fb.return_value = {
            "id": "fb_case_1",
            "user_id": "usr_other",
            "status": "PENDING",
            "analysis_id": "an_1"
        }
        mock_verify.return_value = {"id": "fb_case_1", "status": "VERIFIED"}

        res = self.client.post(
            "/api/analysis/feedback/fb_case_1/review",
            headers={"Authorization": f"Bearer {self.analyst_token}"},
            json={
                "status": "VERIFIED",
                "verified_label": "FAKE",
                "verifier_notes": "Forensic artifact analysis confirms deepfake facial boundary seams."
            }
        )
        self.assertEqual(res.status_code, 200)

    def test_16_analyst_blocked_from_admin_curation(self):
        res = self.client.post(
            "/api/analysis/feedback/dataset/curate",
            headers={"Authorization": f"Bearer {self.analyst_token}"},
            json={"dataset_version": "v_analyst_try"}
        )
        self.assertEqual(res.status_code, 403)
        self.assertIn("administrator privileges", res.get_json().get("error", "").lower())

    def test_17_analyst_blocked_from_admin_retrain_and_promotion(self):
        # Retrain blocked
        res_retrain = self.client.post(
            "/api/models/retrain",
            headers={"Authorization": f"Bearer {self.analyst_token}"},
            json={"candidate_version": "v_cand"}
        )
        self.assertEqual(res_retrain.status_code, 403)

        # Promote blocked
        res_promote = self.client.post(
            "/api/models/candidate/promote",
            headers={"Authorization": f"Bearer {self.analyst_token}"},
            json={"candidate_version": "v_cand"}
        )
        self.assertEqual(res_promote.status_code, 403)

    # =========================================================================
    # 7. Administrator Permissions: Full Access to Curation and Governance
    # =========================================================================
    @patch("backend.evaluation.model_evaluator.DatasetCurator.curate_verified_dataset")
    def test_18_admin_can_curate_dataset(self, mock_curate):
        mock_curate.return_value = {"dataset_version": "v_admin_curated", "total_samples": 10}
        res = self.client.post(
            "/api/analysis/feedback/dataset/curate",
            headers={"Authorization": f"Bearer {self.admin_token}"},
            json={"dataset_version": "v_admin_curated"}
        )
        self.assertEqual(res.status_code, 201)
        self.assertEqual(res.get_json()["manifest"]["total_samples"], 10)

    @patch("backend.evaluation.model_evaluator.ModelRegistry.promote_to_production")
    def test_19_admin_can_promote_candidate(self, mock_promote):
        mock_promote.return_value = True
        res = self.client.post(
            "/api/models/candidate/promote",
            headers={"Authorization": f"Bearer {self.admin_token}"},
            json={"candidate_version": "v2.5.0-candidate"}
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn("promoted to PRODUCTION", res.get_json()["message"])

    # =========================================================================
    # 8. /api/auth/me Endpoint Role Verification
    # =========================================================================
    def test_20_auth_me_endpoint_resolves_roles(self):
        # 1. Ordinary User
        res_user = self.client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {self.user_token}"}
        )
        self.assertEqual(res_user.status_code, 200)
        u_data = res_user.get_json()["user"]
        self.assertEqual(u_data["role"], "user")
        self.assertFalse(u_data["is_admin"])
        self.assertFalse(u_data["is_analyst"])

        # 2. Analyst
        res_analyst = self.client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {self.analyst_token}"}
        )
        self.assertEqual(res_analyst.status_code, 200)
        a_data = res_analyst.get_json()["user"]
        self.assertEqual(a_data["role"], "analyst")
        self.assertFalse(a_data["is_admin"])
        self.assertTrue(a_data["is_analyst"])

        # 3. Administrator
        res_admin = self.client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {self.admin_token}"}
        )
        self.assertEqual(res_admin.status_code, 200)
        adm_data = res_admin.get_json()["user"]
        self.assertEqual(adm_data["role"], "admin")
        self.assertTrue(adm_data["is_admin"])
        self.assertTrue(adm_data["is_analyst"])


if __name__ == "__main__":
    unittest.main()
