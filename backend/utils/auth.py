import os
import time
import logging
from typing import Optional, Dict, Any, Tuple
from functools import wraps
import jwt
from flask import request, jsonify

logger = logging.getLogger("AuthSecurity")

DEFAULT_ADMIN_ROLES = {"admin", "lead_examiner"}
DEFAULT_ANALYST_ROLES = {"analyst", "forensic_reviewer", "reviewer"}
DEFAULT_AUTHORIZED_REVIEWER_ROLES = DEFAULT_ADMIN_ROLES | DEFAULT_ANALYST_ROLES


def get_bearer_token(req=None) -> Optional[str]:
    """
    Extracts the Bearer access token from the request's Authorization header.
    """
    if req is None:
        req = request
    auth_header = req.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    return None


def verify_token(token: str) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """
    Verifies a Supabase Auth JWT token with mandatory cryptographic signature validation.
    
    Security Guarantees:
    1. NEVER accepts unverified tokens or falls back to unverified payload decoding.
    2. Validates cryptographic signature using configured secret/public key or Supabase Auth API.
    3. Enforces expiration (exp), audience (aud), and issuer (iss) claims.
    4. Restricts accepted signing algorithms to authorized algorithms (HS256, RS256, ES256).
    5. Rejects missing, invalid, or unverifiable credentials with informative security errors.
    """
    if not token or not str(token).strip():
        return False, None, "Authentication required: No token provided."

    token_str = str(token).strip()

    # 1. Inspect JWT header (structure, algorithm restriction, key ID)
    try:
        header = jwt.get_unverified_header(token_str)
    except Exception as e:
        return False, None, f"Invalid token format: Malformed JWT header ({str(e)})."

    alg = header.get("alg")
    if not alg or str(alg).lower() == "none":
        return False, None, "Invalid token: Unsigned 'none' algorithm is prohibited."

    allowed_algs_env = os.getenv("SUPABASE_JWT_ALGORITHMS", "HS256,RS256,ES256")
    allowed_algs = [a.strip() for a in allowed_algs_env.split(",") if a.strip()]
    if alg not in allowed_algs:
        return False, None, f"Unsupported signing algorithm '{alg}'. Allowed: {', '.join(allowed_algs)}."

    expected_aud = os.getenv("SUPABASE_JWT_AUDIENCE", "authenticated")
    expected_iss = os.getenv("SUPABASE_JWT_ISSUER")  # Optional strict issuer verification

    # 2. Attempt Local Cryptographic Verification
    jwt_secret = os.getenv("SUPABASE_JWT_SECRET")
    jwt_public_key = os.getenv("SUPABASE_JWT_PUBLIC_KEY")
    jwks_url = os.getenv("SUPABASE_JWKS_URL")

    signing_key = None
    if alg == "HS256" and jwt_secret:
        signing_key = jwt_secret
    elif alg.startswith(("RS", "ES")):
        if jwt_public_key:
            signing_key = jwt_public_key
        elif jwks_url:
            try:
                jwks_client = jwt.PyJWKClient(jwks_url, cache_jwk_set=True, lifespan=3600)
                signing_key = jwks_client.get_signing_key_from_jwt(token_str).key
            except Exception as jwke:
                logger.warning(f"JWKS key resolution failed: {jwke}")

    if signing_key:
        try:
            decode_kwargs: Dict[str, Any] = {
                "jwt": token_str,
                "key": signing_key,
                "algorithms": [alg],
                "options": {
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_aud": bool(expected_aud),
                    "verify_iss": bool(expected_iss)
                }
            }
            if expected_aud:
                decode_kwargs["audience"] = expected_aud
            if expected_iss:
                decode_kwargs["issuer"] = expected_iss

            verified_claims = jwt.decode(**decode_kwargs)

            sub = verified_claims.get("sub")
            if not sub or str(sub).strip() in ("", "None", "null"):
                return False, None, "Invalid token: Token is missing a valid subject identity (sub)."

            role = verified_claims.get("role", "authenticated")
            app_meta = verified_claims.get("app_metadata", {})
            user_meta = verified_claims.get("user_metadata", {})
            email = verified_claims.get("email", "")

            return True, {
                "id": str(sub),
                "email": email,
                "role": role,
                "app_metadata": app_meta if isinstance(app_meta, dict) else {},
                "user_metadata": user_meta if isinstance(user_meta, dict) else {},
                "claims": verified_claims
            }, None

        except jwt.ExpiredSignatureError:
            return False, None, "Session expired: Please sign in again."
        except jwt.InvalidAudienceError:
            return False, None, f"Invalid token audience (expected: '{expected_aud}')."
        except jwt.InvalidIssuerError:
            return False, None, f"Invalid token issuer (expected: '{expected_iss}')."
        except jwt.InvalidSignatureError:
            return False, None, "Invalid token signature: Cryptographic signature verification failed."
        except jwt.InvalidTokenError as e:
            return False, None, f"Invalid authentication token: {str(e)}"

    # 3. If local key is not available or local check didn't apply, attempt remote Supabase Auth API
    try:
        from backend.services.supabase_service import SupabaseService
        client = SupabaseService.get_client()
        res = client.auth.get_user(token_str)
        if res and getattr(res, "user", None):
            sb_user = res.user
            user_id = str(sb_user.id)
            if not user_id or user_id in ("", "None", "null"):
                return False, None, "Invalid session: Supabase Auth returned empty user identity."
            return True, {
                "id": user_id,
                "email": sb_user.email or "",
                "role": getattr(sb_user, "role", "authenticated"),
                "app_metadata": getattr(sb_user, "app_metadata", {}) or {},
                "user_metadata": getattr(sb_user, "user_metadata", {}) or {},
                "claims": {
                    "sub": user_id,
                    "email": sb_user.email or "",
                    "role": getattr(sb_user, "role", "authenticated")
                }
            }, None
        else:
            return False, None, "Authentication failed: Supabase Auth rejected user token."
    except Exception as sb_err:
        logger.warning(f"Remote Supabase Auth probe failed: {sb_err}")

    # 4. Strict Rejection: NO unverified fallback!
    return False, None, "Authentication failed: Unable to verify cryptographic token signature. Local verification key is missing and remote Supabase Auth is unavailable."


def get_authenticated_user(req=None) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[Any, int]]]:
    """
    Convenience helper to extract and authenticate the current user from request headers.
    Returns:
        (user_info, None) on success.
        (None, (error_response, status_code)) on failure.
    """
    if req is None:
        req = request
    token = get_bearer_token(req)
    if not token:
        return None, (jsonify({
            "status": "error",
            "error": "Authentication required. Please sign in to access this resource."
        }), 401)

    is_valid, user_info, err = verify_token(token)
    if not is_valid or not user_info:
        return None, (jsonify({
            "status": "error",
            "error": err or "Invalid or expired session. Please sign in again."
        }), 401)

    return user_info, None


def require_auth(f):
    """
    Decorator for Flask route handlers requiring an authenticated Supabase user session.
    Injects `current_user` into the kwargs of the decorated function.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        user_info, error_resp = get_authenticated_user(request)
        if error_resp:
            return error_resp
        return f(*args, current_user=user_info, **kwargs)
    return decorated_function


def get_user_role(user_info: Optional[Dict[str, Any]]) -> str:
    """
    Resolves the canonical security role ('admin', 'analyst', or 'user') for an authenticated user.
    
    Security Rules:
    1. Machine service_role is strictly rejected and never treated as a human role.
    2. Requires human authenticated session (role == 'authenticated').
    3. Checks trusted server-side claims from app_metadata and server-configured environment whitelists.
    4. Client-editable user_metadata is strictly rejected to prevent privilege escalation.
    5. Fails closed to 'user' if role information is missing or unverified.
    """
    if not user_info or not isinstance(user_info, dict):
        return "user"

    claims = user_info.get("claims") or {}
    top_role = str(user_info.get("role") or claims.get("role") or "").strip().lower()
    if top_role == "service_role" or top_role != "authenticated":
        return "user"

    email = str(user_info.get("email") or "").strip().lower()
    user_id = str(user_info.get("id") or "").strip()

    # 1. Check server-configured Administrator Email whitelist
    env_admin_emails = os.getenv("AUTHORIZED_ADMIN_EMAILS") or os.getenv("ADMIN_EMAILS") or ""
    allowed_admin_emails = {e.strip().lower() for e in env_admin_emails.split(",") if e.strip()}
    if email and email in allowed_admin_emails:
        return "admin"

    # 2. Check server-configured Reviewer/Analyst Email whitelist
    env_reviewer_emails = os.getenv("AUTHORIZED_REVIEWER_EMAILS", "")
    allowed_reviewer_emails = {e.strip().lower() for e in env_reviewer_emails.split(",") if e.strip()}
    if email and email in allowed_reviewer_emails:
        return "analyst"

    # 3. Check trusted app_metadata (signed by Supabase server, immutable by client)
    app_meta = user_info.get("app_metadata") or {}
    if not isinstance(app_meta, dict):
        app_meta = {}

    env_admin_roles = os.getenv("AUTHORIZED_ADMIN_ROLES")
    if env_admin_roles:
        admin_roles = {r.strip().lower() for r in env_admin_roles.split(",") if r.strip()}
    else:
        admin_roles = {r.lower() for r in DEFAULT_ADMIN_ROLES}

    env_analyst_roles = os.getenv("AUTHORIZED_ANALYST_ROLES") or os.getenv("AUTHORIZED_REVIEWER_ROLES")
    if env_analyst_roles:
        analyst_roles = {r.strip().lower() for r in env_analyst_roles.split(",") if r.strip()}
    else:
        analyst_roles = {r.lower() for r in DEFAULT_ANALYST_ROLES}

    user_app_role = app_meta.get("role")
    if user_app_role:
        if isinstance(user_app_role, str):
            r_clean = user_app_role.strip().lower()
            if r_clean in admin_roles:
                return "admin"
            if r_clean in analyst_roles:
                return "analyst"
        elif isinstance(user_app_role, list):
            for r in user_app_role:
                r_clean = str(r).strip().lower()
                if r_clean in admin_roles:
                    return "admin"
                if r_clean in analyst_roles:
                    return "analyst"

    user_app_roles = app_meta.get("roles")
    if isinstance(user_app_roles, list):
        for r in user_app_roles:
            r_clean = str(r).strip().lower()
            if r_clean in admin_roles:
                return "admin"
            if r_clean in analyst_roles:
                return "analyst"

    # Top-level custom claims (e.g., set by Supabase Auth Custom JWT Hook)
    custom_role = claims.get("user_role") or claims.get("app_role")
    if custom_role:
        r_clean = str(custom_role).strip().lower()
        if r_clean in admin_roles:
            return "admin"
        if r_clean in analyst_roles:
            return "analyst"

    # 4. Privilege escalation detection: Warn on untrusted client user_metadata attempts
    user_meta = user_info.get("user_metadata") or {}
    client_claimed_role = user_meta.get("role") or user_meta.get("roles")
    if client_claimed_role:
        logger.warning(
            f"Privilege escalation attempt rejected: User '{user_id}' ({email}) attempted to use "
            f"untrusted user_metadata role '{client_claimed_role}'."
        )

    return "user"


def is_authorized_admin(user_info: Optional[Dict[str, Any]]) -> Tuple[bool, Optional[str]]:
    """
    Validates whether the user has administrator authorization.
    """
    if not user_info or not isinstance(user_info, dict):
        return False, "Invalid user session."

    user_id = user_info.get("id")
    if not user_id or str(user_id).strip() in ("", "None", "null"):
        return False, "Missing user identity in session."

    role = get_user_role(user_info)
    if role == "admin":
        return True, None

    return False, "Forbidden: Operation requires administrator privileges."


def is_authorized_analyst_or_admin(user_info: Optional[Dict[str, Any]]) -> Tuple[bool, Optional[str]]:
    """
    Validates whether the user has analyst or administrator authorization.
    """
    if not user_info or not isinstance(user_info, dict):
        return False, "Invalid user session."

    user_id = user_info.get("id")
    if not user_id or str(user_id).strip() in ("", "None", "null"):
        return False, "Missing user identity in session."

    role = get_user_role(user_info)
    if role in ("admin", "analyst"):
        return True, None

    return False, "Forbidden: User does not have reviewer privileges (analyst or administrator required)."


def is_authorized_reviewer(user_info: Optional[Dict[str, Any]]) -> Tuple[bool, Optional[str]]:
    """
    Backward-compatible alias for is_authorized_analyst_or_admin.
    """
    return is_authorized_analyst_or_admin(user_info)


def require_admin(f):
    """
    Decorator for Flask route handlers requiring an authorized administrator.
    Injects `current_user` into the kwargs of the decorated function.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        user_info, error_resp = get_authenticated_user(request)
        if error_resp:
            return error_resp
        authorized, reason = is_authorized_admin(user_info)
        if not authorized:
            return jsonify({
                "status": "error",
                "error": reason or "Forbidden: Administrator privileges required."
            }), 403
        return f(*args, current_user=user_info, **kwargs)
    return decorated_function


def require_analyst_or_admin(f):
    """
    Decorator for Flask route handlers requiring analyst or administrator privileges.
    Injects `current_user` into the kwargs of the decorated function.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        user_info, error_resp = get_authenticated_user(request)
        if error_resp:
            return error_resp
        authorized, reason = is_authorized_analyst_or_admin(user_info)
        if not authorized:
            return jsonify({
                "status": "error",
                "error": reason or "Forbidden: Analyst or administrator privileges required."
            }), 403
        return f(*args, current_user=user_info, **kwargs)
    return decorated_function


def require_reviewer(f):
    """
    Backward-compatible alias for require_analyst_or_admin.
    """
    return require_analyst_or_admin(f)


