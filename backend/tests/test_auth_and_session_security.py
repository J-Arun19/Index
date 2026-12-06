import os
import time
import unittest
from unittest.mock import patch
import jwt
from flask import Flask, jsonify
from backend.config import Config
from backend.api.upload import upload_bp, set_upload_owner
from backend.api.analysis import analysis_bp
from backend.utils.auth import verify_token, get_bearer_token, get_authenticated_user, require_auth


def create_mock_jwt(sub: str, email: str = "test@example.com", expires_in: int = 3600, role: str = "authenticated"):
    payload = {
        "sub": sub,
        "email": email,
        "role": role,
        "aud": "authenticated",
        "exp": int(time.time()) + expires_in,
        "iat": int(time.time()),
        "user_metadata": {"full_name": f"User {sub}"}
    }
    return jwt.encode(payload, "secret-key", algorithm="HS256")


class AuthAndSessionSecurityTestCase(unittest.TestCase):
    def setUp(self):
        self.old_jwt_secret = os.environ.get("SUPABASE_JWT_SECRET")
        self.old_jwt_aud = os.environ.get("SUPABASE_JWT_AUDIENCE")
        os.environ["SUPABASE_JWT_SECRET"] = "secret-key"
        os.environ["SUPABASE_JWT_AUDIENCE"] = "authenticated"

        self.app = Flask(__name__)
        self.app.config['TESTING'] = True
        self.app.config['UPLOAD_FOLDER'] = Config.UPLOAD_FOLDER
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        self.app.register_blueprint(upload_bp, url_prefix='/api')
        self.app.register_blueprint(analysis_bp, url_prefix='/api')

        # Dummy protected endpoint with @require_auth decorator for direct testing
        @self.app.route('/api/test-protected', methods=['GET'])
        @require_auth
        def test_protected(current_user):
            return jsonify({"status": "success", "user": current_user}), 200

        self.client = self.app.test_client()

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
    # SCENARIO 1: Fresh Browser Session / Unauthenticated Access
    # =========================================================================
    def test_scenario_1_unauthenticated_requests(self):
        """
        Scenario 1: Fresh session without authentication token:
        - Querying specific user history without token must return 401 Unauthorized.
        - Calling history without user_id returns safe empty list [] (no data leak).
        - Protected endpoint returns 401.
        """
        # 1. Accessing another user's history unauthenticated -> 401
        res = self.client.get('/api/history?user_id=usr_alice_123')
        self.assertEqual(res.status_code, 401)
        data = res.get_json()
        self.assertIn("Authentication required", data.get("error", ""))

        # 2. General history without token -> returns empty list
        res_empty = self.client.get('/api/history')
        self.assertEqual(res_empty.status_code, 200)
        self.assertEqual(res_empty.get_json().get("history"), [])

        # 3. Protected endpoint without token -> 401
        res_prot = self.client.get('/api/test-protected')
        self.assertEqual(res_prot.status_code, 401)
        self.assertIn("Authentication required", res_prot.get_json().get("error", ""))

    # =========================================================================
    # SCENARIO 2: Valid User Authentication
    # =========================================================================
    @patch('backend.api.analysis.get_analyses_by_user')
    def test_scenario_2_valid_user_authentication(self, mock_get_analyses):
        """
        Scenario 2: User A signs in with a valid token:
        - User A's token grants access to User A's history.
        - Protected routes properly recognize User A.
        """
        mock_get_analyses.return_value = [
            {"id": "analysis_1", "file_name": "photo_a.jpg", "prediction": "REAL"}
        ]
        user_a_token = create_mock_jwt(sub="usr_alice_123", email="alice@example.com")

        # History with Bearer token
        res = self.client.get(
            '/api/history',
            headers={'Authorization': f'Bearer {user_a_token}'}
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(len(data.get("history")), 1)
        mock_get_analyses.assert_called_with("usr_alice_123")

        # Protected route with Bearer token
        res_prot = self.client.get(
            '/api/test-protected',
            headers={'Authorization': f'Bearer {user_a_token}'}
        )
        self.assertEqual(res_prot.status_code, 200)
        self.assertEqual(res_prot.get_json()["user"]["id"], "usr_alice_123")

    # =========================================================================
    # SCENARIO 3: Log Out / Session Cleared
    # =========================================================================
    def test_scenario_3_logged_out_request_blocked(self):
        """
        Scenario 3: After logout, credentials are cleared:
        - Subsequent calls without Authorization header are immediately blocked.
        """
        # Call with no token or empty Authorization header
        res = self.client.get('/api/test-protected', headers={'Authorization': ''})
        self.assertEqual(res.status_code, 401)

        res2 = self.client.get('/api/history?user_id=usr_alice_123')
        self.assertEqual(res2.status_code, 401)

    # =========================================================================
    # SCENARIO 4: Direct Protected Resource Access After Logout / Without Token
    # =========================================================================
    @patch('backend.api.analysis.get_analysis_by_id')
    def test_scenario_4_protected_record_access_denied_without_auth(self, mock_get_by_id):
        """
        Scenario 4: Direct URL access to a registered user's private analysis record:
        - Must return 401 if unauthenticated.
        """
        mock_get_by_id.return_value = {
            "id": "analysis_private_999",
            "owner_id": "usr_alice_123",
            "file_name": "private.jpg",
            "prediction": "FAKE"
        }

        # Direct access with no token
        res = self.client.get('/api/analysis/analysis_private_999')
        self.assertEqual(res.status_code, 401)
        self.assertIn("Authentication required", res.get_json().get("error", ""))

    # =========================================================================
    # SCENARIO 5: Cross-User Tenant Isolation (User B cannot access User A's data)
    # =========================================================================
    @patch('backend.api.analysis.get_analysis_by_id')
    def test_scenario_5_user_b_cannot_see_user_a_data(self, mock_get_by_id):
        """
        Scenario 5: User B cannot access User A's analyses or media uploads:
        - Querying User A's history with User B's token returns 403 Forbidden.
        - Viewing User A's analysis record with User B's token returns 403 Forbidden.
        - Downloading User A's uploaded file with User B's token returns 403 Forbidden.
        """
        user_b_token = create_mock_jwt(sub="usr_bob_456", email="bob@example.com")

        # 1. User B queries User A's history
        res_history = self.client.get(
            '/api/history?user_id=usr_alice_123',
            headers={'Authorization': f'Bearer {user_b_token}'}
        )
        self.assertEqual(res_history.status_code, 403)
        self.assertIn("Access denied", res_history.get_json().get("error", ""))

        # 2. User B tries to view User A's private analysis record
        mock_get_by_id.return_value = {
            "id": "analysis_alice_001",
            "owner_id": "usr_alice_123",
            "file_name": "confidential_evidence.jpg",
            "prediction": "FAKE"
        }
        res_record = self.client.get(
            '/api/analysis/analysis_alice_001',
            headers={'Authorization': f'Bearer {user_b_token}'}
        )
        self.assertEqual(res_record.status_code, 403)
        self.assertIn("Access denied", res_record.get_json().get("error", ""))

        # 3. User B tries to download User A's private file
        file_alice_id = "33333333-aaaa-5555-8888-333333333333"
        filename_alice = f"{file_alice_id}_alice_doc.jpg"
        file_path = os.path.join(Config.UPLOAD_FOLDER, filename_alice)
        with open(file_path, "wb") as f:
            f.write(b"ALICE_CONFIDENTIAL_FORENSIC_DATA")

        set_upload_owner(file_alice_id, "usr_alice_123")

        res_upload = self.client.get(
            f'/api/analysis/uploads/{filename_alice}',
            headers={'Authorization': f'Bearer {user_b_token}'}
        )
        self.assertEqual(res_upload.status_code, 403)
        self.assertIn("Access denied", res_upload.get_json().get("error", ""))

    # =========================================================================
    # SCENARIO 6: Expired or Invalidated Sessions
    # =========================================================================
    def test_scenario_6_expired_and_invalid_tokens_rejected(self):
        """
        Scenario 6: Expired or malformed sessions:
        - Expired token (exp in past) -> 401 Unauthorized with "Session expired".
        - Malformed/garbage token -> 401 Unauthorized.
        - Missing subject (sub) -> 401 Unauthorized.
        """
        # 1. Expired token
        expired_token = create_mock_jwt(sub="usr_alice_123", expires_in=-3600)
        res_exp = self.client.get(
            '/api/test-protected',
            headers={'Authorization': f'Bearer {expired_token}'}
        )
        self.assertEqual(res_exp.status_code, 401)
        self.assertIn("Session expired", res_exp.get_json().get("error", ""))

        # 2. Corrupted token
        res_corrupt = self.client.get(
            '/api/test-protected',
            headers={'Authorization': 'Bearer NOT_A_REAL_JWT_TOKEN'}
        )
        self.assertEqual(res_corrupt.status_code, 401)
        err_msg = res_corrupt.get_json().get("error", "")
        self.assertTrue("Invalid token" in err_msg or "Invalid authentication token" in err_msg)

        # 3. Token missing sub
        empty_sub_payload = {"email": "no_sub@example.com", "aud": "authenticated", "exp": int(time.time()) + 3600}
        bad_token = jwt.encode(empty_sub_payload, "secret-key", algorithm="HS256")
        res_bad = self.client.get(
            '/api/test-protected',
            headers={'Authorization': f'Bearer {bad_token}'}
        )
        self.assertEqual(res_bad.status_code, 401)
        err_msg_bad = res_bad.get_json().get("error", "").lower()
        self.assertTrue("subject" in err_msg_bad or "user identity" in err_msg_bad)

    # =========================================================================
    # SCENARIO 7: Valid Session Persistence & Isolation
    # =========================================================================
    @patch('backend.api.analysis.get_analyses_by_user')
    def test_scenario_7_session_persistence_without_leakage(self, mock_get_analyses):
        """
        Scenario 7: Repeating requests with a valid token maintains authentication
        and only delivers data for that specific authenticated user.
        """
        mock_get_analyses.return_value = [
            {"id": "a1", "file_name": "f1.jpg"},
            {"id": "a2", "file_name": "f2.jpg"}
        ]
        user_a_token = create_mock_jwt(sub="usr_alice_123", expires_in=1800)

        # First request
        res1 = self.client.get('/api/history', headers={'Authorization': f'Bearer {user_a_token}'})
        self.assertEqual(res1.status_code, 200)

        # Second request (simulating page reload or subsequent tab navigation)
        res2 = self.client.get('/api/history', headers={'Authorization': f'Bearer {user_a_token}'})
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(len(res2.get_json()["history"]), 2)
        mock_get_analyses.assert_called_with("usr_alice_123")


class AuthUtilityUnitTests(unittest.TestCase):
    def setUp(self):
        self.old_jwt_secret = os.environ.get("SUPABASE_JWT_SECRET")
        self.old_jwt_aud = os.environ.get("SUPABASE_JWT_AUDIENCE")
        os.environ["SUPABASE_JWT_SECRET"] = "secret-key"
        os.environ["SUPABASE_JWT_AUDIENCE"] = "authenticated"

    def tearDown(self):
        if self.old_jwt_secret:
            os.environ["SUPABASE_JWT_SECRET"] = self.old_jwt_secret
        else:
            os.environ.pop("SUPABASE_JWT_SECRET", None)
        if self.old_jwt_aud:
            os.environ["SUPABASE_JWT_AUDIENCE"] = self.old_jwt_aud
        else:
            os.environ.pop("SUPABASE_JWT_AUDIENCE", None)

    def test_verify_token_valid(self):
        token = create_mock_jwt(sub="usr_test_100", email="test100@example.com")
        is_valid, user_info, err = verify_token(token)
        self.assertTrue(is_valid)
        self.assertIsNone(err)
        self.assertEqual(user_info["id"], "usr_test_100")
        self.assertEqual(user_info["email"], "test100@example.com")

    def test_verify_token_expired(self):
        token = create_mock_jwt(sub="usr_test_100", expires_in=-10)
        is_valid, user_info, err = verify_token(token)
        self.assertFalse(is_valid)
        self.assertIsNone(user_info)
        self.assertIn("Session expired", err)

    def test_verify_token_empty(self):
        is_valid, user_info, err = verify_token("")
        self.assertFalse(is_valid)
        self.assertIn("No token provided", err)

    def test_get_bearer_token(self):
        class DummyRequest:
            def __init__(self, auth_header):
                self.headers = {"Authorization": auth_header}

        self.assertEqual(get_bearer_token(DummyRequest("Bearer my_token_123")), "my_token_123")
        self.assertIsNone(get_bearer_token(DummyRequest("Basic my_token_123")))
        self.assertIsNone(get_bearer_token(DummyRequest("")))


if __name__ == "__main__":
    unittest.main()

