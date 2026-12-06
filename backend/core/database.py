import os
import logging
from typing import Dict, Any, List, Optional
from backend.services.supabase_service import SupabaseService
from backend.services.database_service import DatabaseService

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("DatabaseWrapper")

_use_supabase = False
_db_initialized = False

def init_db():
    """
    Initializes the Supabase database connection and storage buckets.
    Supabase is the sole persistent database. SQLite is not used.
    """
    global _use_supabase, _db_initialized
    if _db_initialized:
        return _use_supabase
    try:
        SupabaseService.initialize()
        if SupabaseService.verify_connection():
            _use_supabase = True
            DatabaseService.initialize_storage()
            logger.info("Database Wrapper: Supabase backend connected and active.")
        else:
            _use_supabase = False
            logger.error("Database Wrapper: Supabase connection failed. Please check credentials.")
    except Exception as e:
        _use_supabase = False
        logger.error(f"Database Wrapper: Supabase initialization error: {str(e)}")
    finally:
        _db_initialized = True
    return _use_supabase

def create_user(name: str, email: str, password_hash: str) -> Optional[int]:
    """
    Creates a new user in Supabase PostgreSQL.
    """
    if not _use_supabase:
        logger.error("Supabase unavailable. User creation aborted.")
        return None
    return DatabaseService.create_user(name, email, password_hash)

def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """
    Retrieves a user profile from Supabase PostgreSQL by email.
    """
    if not _use_supabase:
        logger.error("Supabase unavailable. User lookup aborted.")
        return None
    return DatabaseService.get_user_by_email(email)

def save_analysis(analysis_id, user_id, user_name, file_name, media_type, prediction, confidence, report_path):
    """
    Saves analysis results and associated media/report metadata in Supabase PostgreSQL & Storage.
    """
    if not _db_initialized:
        init_db()
    if not _use_supabase:
        logger.error("Supabase unavailable. Analysis save aborted.")
        return False

    try:
        backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        local_path = os.path.join(backend_dir, 'uploads', file_name)
        
        folder = "images" if media_type.lower() == "image" else "videos"
        extension = os.path.splitext(file_name)[1]
        destination_path = f"{folder}/{analysis_id}{extension}"
        
        supabase_file_path = None
        if os.path.exists(local_path):
            supabase_file_path = SupabaseService.upload_media(local_path, destination_path)
        
        supabase_report_path = None
        if report_path and os.path.exists(report_path):
            report_filename = f"report_{analysis_id}.pdf"
            supabase_report_path = SupabaseService.upload_report(report_path, report_filename)
            
            if supabase_report_path:
                bucket = os.getenv("SUPABASE_REPORTS_BUCKET", "reports")
                public_report_url = SupabaseService.get_client().storage.from_(bucket).get_public_url(report_filename)
                file_size = os.path.getsize(report_path)
                DatabaseService.save_report_metadata(
                    analysis_id=analysis_id,
                    report_url=public_report_url,
                    file_size=file_size,
                    report_path=supabase_report_path
                )

        return DatabaseService.save_analysis(
            analysis_id=analysis_id,
            user_id=user_id,
            user_name=user_name,
            file_name=file_name,
            media_type=media_type,
            prediction=prediction,
            confidence=confidence,
            report_path=report_path,
            file_path=supabase_file_path
        )
    except Exception as e:
        logger.error(f"Supabase save_analysis failed: {str(e)}")
        return False

def get_analyses_by_user(user_id):
    """
    Fetches analysis history for a user from Supabase PostgreSQL.
    Supports both legacy integer user IDs and Supabase Auth string UUIDs.
    """
    if not _db_initialized:
        init_db()
    if not _use_supabase:
        logger.error("Supabase unavailable. History lookup aborted.")
        return []
    try:
        return DatabaseService.get_analysis_history(user_id)
    except Exception as e:
        logger.error(f"Supabase analysis lookup failed for user {user_id}: {str(e)}")
        return []


def get_analysis_by_id(analysis_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieves a single analysis run record by its ID.
    """
    if not _db_initialized:
        init_db()
    if not _use_supabase:
        logger.error("Supabase unavailable. Analysis lookup aborted.")
        return None
    try:
        return DatabaseService.get_analysis_by_id(analysis_id)
    except Exception as e:
        logger.error(f"Supabase analysis lookup failed for {analysis_id}: {str(e)}")
        return None

def get_agent_logs(analysis_id: str) -> List[Dict[str, Any]]:
    """
    Retrieves agent logs for an analysis ID.
    """
    if not _db_initialized:
        init_db()
    if not _use_supabase:
        return []
    try:
        return DatabaseService.get_agent_logs(analysis_id)
    except Exception as e:
        logger.error(f"Supabase agent logs lookup failed for {analysis_id}: {str(e)}")
        return []

def create_monitoring_session(session_id: str, user_id: Optional[int], user_name: str) -> bool:
    """
    Creates a monitoring session record in Supabase PostgreSQL.
    """
    if not _use_supabase:
        logger.error("Supabase unavailable. Monitoring session creation aborted.")
        return False
    return DatabaseService.create_monitoring_session(session_id, user_id, user_name)

def update_monitoring_session(session_id: str, stats: Dict[str, Any]) -> bool:
    """
    Updates a monitoring session record in Supabase PostgreSQL.
    """
    if not _use_supabase:
        logger.error("Supabase unavailable. Monitoring session update aborted.")
        return False
    return DatabaseService.update_monitoring_session(session_id, stats)

def log_monitoring_event(session_id: str, event_id: str, verdict: str, confidence: float, risk_level: str, latency_ms: float, trigger_reason: str) -> bool:
    """
    Logs a monitoring detection event in Supabase PostgreSQL.
    """
    if not _use_supabase:
        logger.error("Supabase unavailable. Monitoring event logging aborted.")
        return False
    return DatabaseService.log_monitoring_event(session_id, event_id, verdict, confidence, risk_level, latency_ms, trigger_reason)

def get_user_monitoring_sessions(user_id):
    """
    Fetches user monitoring sessions from Supabase PostgreSQL.
    """
    if not _use_supabase:
        logger.error("Supabase unavailable. Monitoring session lookup aborted.")
        return []
    try:
        return DatabaseService.get_user_monitoring_sessions(int(user_id))
    except Exception as e:
        logger.error(f"Supabase monitoring lookup failed for user {user_id}: {str(e)}")
        return []

# ==============================================================================
# Feedback-Driven Learning Database Layer
# ==============================================================================

class FeedbackPersistenceResult(dict):
    """
    Structured result for feedback persistence operations.
    Evaluates to True if feedback was successfully preserved (Supabase or local fallback),
    and exposes explicit storage tier, Supabase status, and record data.
    """
    def __init__(
        self,
        success: bool,
        storage_tier: str,
        persisted_in_supabase: bool,
        feedback: Dict[str, Any],
        error: Optional[str] = None
    ):
        super().__init__(
            success=success,
            storage_tier=storage_tier,
            persisted_in_supabase=persisted_in_supabase,
            feedback=feedback,
            error=error
        )
        self.success = success
        self.storage_tier = storage_tier
        self.persisted_in_supabase = persisted_in_supabase
        self.feedback = feedback
        self.error = error

    def __bool__(self):
        return self.success


def _get_local_feedback_dir():
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    feedback_dir = os.path.join(backend_dir, 'reports', 'feedback')
    os.makedirs(feedback_dir, exist_ok=True)
    return feedback_dir

def save_analysis_feedback(feedback_data: Dict[str, Any]) -> FeedbackPersistenceResult:
    """
    Saves feedback with explicit storage-tier attribution and local fallback protection.
    Never misreports local-only saves as remote Supabase persistence.
    """
    feedback_id = feedback_data.get("id")
    local_saved = False
    supabase_saved = False
    supabase_error = None

    # 1. Attempt Supabase persistence if enabled
    if _use_supabase:
        try:
            supabase_saved = DatabaseService.save_analysis_feedback(feedback_data)
            if not supabase_saved:
                supabase_error = "Supabase persistence returned False (check schema cache / table existence)."
        except Exception as se:
            supabase_error = str(se)
            logger.warning(f"Supabase feedback save error: {se}")

    # Set explicit storage tier metadata
    feedback_data["persisted_in_supabase"] = supabase_saved
    feedback_data["storage_tier"] = "supabase" if supabase_saved else "local_fallback"
    feedback_data["sync_pending"] = not supabase_saved

    # 2. Persist to local filesystem fallback (guaranteed resilience across restarts)
    try:
        import json
        fdir = _get_local_feedback_dir()
        local_path = os.path.join(fdir, f"feedback_{feedback_id}.json")
        with open(local_path, "w", encoding="utf-8") as f:
            json.dump(feedback_data, f, indent=2)
        local_saved = True
    except Exception as le:
        logger.error(f"Local feedback save error: {le}")

    overall_success = supabase_saved or local_saved
    tier = "supabase" if supabase_saved else ("local_fallback" if local_saved else "failed")
    err = None if supabase_saved else (supabase_error if local_saved else f"Local and remote persistence failed: {supabase_error}")

    return FeedbackPersistenceResult(
        success=overall_success,
        storage_tier=tier,
        persisted_in_supabase=supabase_saved,
        feedback=feedback_data,
        error=err
    )

def get_analysis_feedback(analysis_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieves feedback for an analysis from Supabase, or from local fallback storage.
    Explicitly tags the storage tier and remote persistence status.
    """
    if _use_supabase:
        try:
            fb = DatabaseService.get_analysis_feedback(analysis_id)
            if fb:
                fb["persisted_in_supabase"] = True
                fb["storage_tier"] = "supabase"
                fb["sync_pending"] = False
                return fb
        except Exception as e:
            logger.warning(f"Supabase feedback fetch error: {e}")

    # Fallback to local files
    try:
        import json
        fdir = _get_local_feedback_dir()
        matches = []
        for fname in os.listdir(fdir):
            if fname.endswith(".json"):
                fpath = os.path.join(fdir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    item = json.load(f)
                    if item.get("analysis_id") == analysis_id:
                        matches.append(item)
        if matches:
            matches.sort(key=lambda x: x.get("created_at", ""), reverse=True)
            res = matches[0]
            if "storage_tier" not in res:
                res["storage_tier"] = "supabase" if res.get("persisted_in_supabase") else "local_fallback"
            if "persisted_in_supabase" not in res:
                res["persisted_in_supabase"] = False
            return res
    except Exception as le:
        logger.warning(f"Local feedback fetch error: {le}")

    return None

def get_feedback_queue(status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieves all feedback records for expert forensic review queue.
    Supports filtering by status: 'PENDING', 'VERIFIED', 'REJECTED', 'USED_FOR_TRAINING', or 'ALL'.
    """
    results: List[Dict[str, Any]] = []
    if _use_supabase:
        try:
            results = DatabaseService.get_feedback_queue(status_filter)
            if results:
                return results
        except Exception as e:
            logger.warning(f"Supabase queue fetch error: {e}")

    # Fallback to local files
    try:
        import json
        fdir = _get_local_feedback_dir()
        sf = status_filter.upper() if status_filter and status_filter.upper() != "ALL" else None
        for fname in os.listdir(fdir):
            if fname.endswith(".json"):
                fpath = os.path.join(fdir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    item = json.load(f)
                    item_status = (item.get("status") or item.get("verification_status") or "PENDING").upper()
                    if not sf or item_status == sf or item.get("verification_status") == sf:
                        results.append(item)
        results.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    except Exception as le:
        logger.warning(f"Local queue fetch error: {le}")

    return results

def get_feedback_by_id(feedback_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieves a feedback record by its feedback ID from Supabase, or from local fallback storage.
    """
    if _use_supabase:
        try:
            fb = DatabaseService.get_feedback_by_id(feedback_id)
            if fb:
                if "storage_tier" not in fb:
                    fb["storage_tier"] = "supabase"
                if "persisted_in_supabase" not in fb:
                    fb["persisted_in_supabase"] = True
                return fb
        except Exception as e:
            logger.warning(f"Supabase feedback fetch by id error: {e}")

    # Fallback to local files
    try:
        import json
        fdir = _get_local_feedback_dir()
        local_path = os.path.join(fdir, f"feedback_{feedback_id}.json")
        if os.path.exists(local_path):
            with open(local_path, "r", encoding="utf-8") as f:
                item = json.load(f)
                if "storage_tier" not in item:
                    item["storage_tier"] = "supabase" if item.get("persisted_in_supabase") else "local_fallback"
                return item

        # Scan folder for matching ID
        if os.path.exists(fdir):
            for fname in os.listdir(fdir):
                if fname.endswith(".json"):
                    fpath = os.path.join(fdir, fname)
                    with open(fpath, "r", encoding="utf-8") as f:
                        item = json.load(f)
                        if item.get("id") == feedback_id:
                            if "storage_tier" not in item:
                                item["storage_tier"] = "supabase" if item.get("persisted_in_supabase") else "local_fallback"
                            return item
    except Exception as le:
        logger.warning(f"Local feedback fetch by id error: {le}")

    return None

def set_feedback_training_eligibility(feedback_id: str, eligible: bool) -> bool:
    """
    Independently sets eligible_for_training flag on a verified feedback record.
    Decoupled from human reviewer label verification.
    """
    import json
    local_saved = False
    supabase_saved = False

    try:
        fdir = _get_local_feedback_dir()
        local_path = os.path.join(fdir, f"feedback_{feedback_id}.json")
        target_path = None
        item = None
        if os.path.exists(local_path):
            target_path = local_path
            with open(local_path, "r", encoding="utf-8") as f:
                item = json.load(f)
        else:
            if os.path.exists(fdir):
                for fname in os.listdir(fdir):
                    if fname.endswith(".json"):
                        fp = os.path.join(fdir, fname)
                        with open(fp, "r", encoding="utf-8") as f:
                            c = json.load(f)
                            if c.get("id") == feedback_id:
                                target_path = fp
                                item = c
                                break
        if target_path and item:
            item["eligible_for_training"] = eligible
            with open(target_path, "w", encoding="utf-8") as f:
                json.dump(item, f, indent=2)
            local_saved = True
    except Exception as le:
        logger.warning(f"Local eligibility update warning: {le}")

    if _use_supabase:
        try:
            supabase_saved = DatabaseService.set_feedback_training_eligibility(feedback_id, eligible)
        except Exception as se:
            logger.warning(f"Supabase eligibility update error: {se}")

    return supabase_saved or local_saved


def verify_feedback(
    feedback_id: str,
    verification_status: str,
    verifier_notes: str,
    verified_by: str,
    verified_label: Optional[str] = None
) -> bool:
    """
    Updates the verification status of a feedback item by an authorized human reviewer.
    Strictly decouples label determination from dataset training eligibility:
    eligible_for_training is ALWAYS set to False here, and may only be certified
    by the independent DatasetCurator validation workflow.
    """
    import datetime
    import json

    v_upper = verification_status.strip().upper()
    clean_label = verified_label.strip().upper() if verified_label else None

    if v_upper in ("VERIFIED", "VERIFIED_CORRECT", "VERIFIED_INCORRECT"):
        status = "VERIFIED"
    elif v_upper in ("REJECTED", "DISMISSED"):
        status = "REJECTED"
    else:
        status = "PENDING"

    # Strictly False upon review: independent curation workflow certifies training eligibility
    eligible = False

    verified_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

    local_saved = False
    supabase_saved = False

    # Update local fallback
    try:
        fdir = _get_local_feedback_dir()
        local_path = os.path.join(fdir, f"feedback_{feedback_id}.json")
        target_path = None
        item = None

        if os.path.exists(local_path):
            target_path = local_path
            with open(local_path, "r", encoding="utf-8") as f:
                item = json.load(f)
        else:
            # Check other json files in folder
            if os.path.exists(fdir):
                for fname in os.listdir(fdir):
                    if fname.endswith(".json"):
                        fpath = os.path.join(fdir, fname)
                        with open(fpath, "r", encoding="utf-8") as f:
                            candidate = json.load(f)
                            if candidate.get("id") == feedback_id:
                                target_path = fpath
                                item = candidate
                                break

        if target_path and item:
            item["status"] = status
            item["verification_status"] = v_upper
            if clean_label:
                item["verified_label"] = clean_label
            item["verifier_notes"] = verifier_notes
            item["verified_by"] = verified_by
            item["verified_at"] = verified_at
            item["eligible_for_training"] = eligible
            with open(target_path, "w", encoding="utf-8") as f:
                json.dump(item, f, indent=2)
            local_saved = True
    except Exception as le:
        logger.warning(f"Local feedback verification update warning: {le}")

    if _use_supabase:
        try:
            supabase_saved = DatabaseService.verify_feedback(feedback_id, verification_status, verifier_notes, verified_by, clean_label)
        except Exception as se:
            logger.warning(f"Supabase verification update error: {se}")

    return supabase_saved or local_saved


def _safe_append_audit_entry(audit_file: str, entry: Dict[str, Any]) -> bool:
    """
    Appends an audit entry to a JSONL log file using platform-appropriate file locking
    and forced disk synchronization (fsync).
    
    LIMITATION NOTICE:
    Local filesystem JSONL storage is not immutable or tamper-proof against privileged host
    access. It serves as a local diagnostic audit record. Production compliance requires remote
    WORM / append-only cloud audit sinks.
    """
    import json
    import sys
    try:
        os.makedirs(os.path.dirname(audit_file), exist_ok=True)
        # Use r+b or a+b to permit file locking
        mode = "r+b" if os.path.exists(audit_file) else "a+b"
        with open(audit_file, mode) as f:
            # Platform-specific advisory file lock
            try:
                if sys.platform == "win32":
                    import msvcrt
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            except Exception as le:
                logger.warning(f"Advisory file locking warning: {le}")

            try:
                f.seek(0, os.SEEK_END)
                line = (json.dumps(entry) + "\n").encode("utf-8")
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
                return True
            finally:
                try:
                    if sys.platform == "win32":
                        import msvcrt
                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
    except Exception as e:
        logger.error(f"Audit log write failed: {e}")
        return False


def record_feedback_audit_intent(
    feedback_id: str,
    reviewer_user_id: str,
    reviewer_email: str,
    intended_action: str,
    intended_label: Optional[str],
    previous_status: Optional[str],
    verifier_notes: str,
    extra: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Records a pre-review audit intent BEFORE modifying feedback state in database.
    If this write fails, the review operation must be aborted.
    """
    import datetime
    reports_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
    audit_file = os.path.join(reports_dir, "feedback_audit.jsonl")

    entry = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "event_type": "REVIEW_INTENT",
        "feedback_id": feedback_id,
        "reviewer_user_id": reviewer_user_id,
        "reviewer_email": reviewer_email,
        "intended_action": intended_action,
        "intended_label": intended_label,
        "previous_status": previous_status,
        "verifier_notes": verifier_notes
    }
    if extra and isinstance(extra, dict):
        entry.update(extra)

    return _safe_append_audit_entry(audit_file, entry)


def record_feedback_audit_outcome(
    feedback_id: str,
    reviewer_user_id: str,
    reviewer_email: str,
    action: str,
    verified_label: Optional[str],
    previous_status: Optional[str],
    verifier_notes: str,
    success: bool,
    error: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Records the final outcome of a review operation AFTER database update.
    """
    import datetime
    reports_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
    audit_file = os.path.join(reports_dir, "feedback_audit.jsonl")

    entry = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "event_type": "REVIEW_OUTCOME",
        "feedback_id": feedback_id,
        "reviewer_user_id": reviewer_user_id,
        "reviewer_email": reviewer_email,
        "action": action,
        "verified_label": verified_label,
        "previous_status": previous_status,
        "verifier_notes": verifier_notes,
        "success": success
    }
    if error:
        entry["error"] = error
    if extra and isinstance(extra, dict):
        entry.update(extra)

    return _safe_append_audit_entry(audit_file, entry)


def record_feedback_audit_log(
    feedback_id: str,
    reviewer_user_id: str,
    reviewer_email: str,
    action: str,
    verified_label: Optional[str],
    previous_status: Optional[str],
    verifier_notes: str,
    extra: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Backward-compatible entry point for audit logging; records outcome.
    """
    return record_feedback_audit_outcome(
        feedback_id=feedback_id,
        reviewer_user_id=reviewer_user_id,
        reviewer_email=reviewer_email,
        action=action,
        verified_label=verified_label,
        previous_status=previous_status,
        verifier_notes=verifier_notes,
        success=True,
        extra=extra
    )

def mark_feedback_used_for_training(feedback_ids: List[str], dataset_version: str) -> bool:
    """
    Marks feedback items as USED_FOR_TRAINING and attaches dataset_version.
    """
    import json
    try:
        fdir = _get_local_feedback_dir()
        for fid in feedback_ids:
            local_path = os.path.join(fdir, f"feedback_{fid}.json")
            if os.path.exists(local_path):
                with open(local_path, "r", encoding="utf-8") as f:
                    item = json.load(f)
                item["status"] = "USED_FOR_TRAINING"
                item["dataset_version"] = dataset_version
                with open(local_path, "w", encoding="utf-8") as f:
                    json.dump(item, f, indent=2)
    except Exception as le:
        logger.warning(f"Local mark used for training warning: {le}")

    if _use_supabase:
        try:
            return DatabaseService.mark_feedback_used_for_training(feedback_ids, dataset_version)
        except Exception as se:
            logger.warning(f"Supabase mark used for training error: {se}")

    return True

def get_verified_training_dataset() -> List[Dict[str, Any]]:
    """
    Extracts only verified feedback records marked as eligible_for_training=True.
    Unverified feedback is strictly excluded.
    """
    if _use_supabase:
        try:
            items = DatabaseService.get_verified_training_dataset()
            if items:
                return items
        except Exception as e:
            logger.warning(f"Supabase dataset fetch error: {e}")

    # Fallback to local files
    verified_items: List[Dict[str, Any]] = []
    try:
        import json
        fdir = _get_local_feedback_dir()
        for fname in os.listdir(fdir):
            if fname.endswith(".json"):
                fpath = os.path.join(fdir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    item = json.load(f)
                    if item.get("eligible_for_training") is True:
                        verified_items.append(item)
    except Exception as le:
        logger.warning(f"Local dataset fetch error: {le}")

    return verified_items

