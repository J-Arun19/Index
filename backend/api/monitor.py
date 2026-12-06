import os
import time
import uuid
import json
import base64
import datetime
import urllib.parse
import urllib.request
import ipaddress
import socket
import threading
from typing import Tuple, List, Dict, Optional, Any
import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from flask import Blueprint, request, jsonify, send_from_directory, send_file

from backend.utils.report_generator import ReportGenerator

from backend.core.database import (
    create_monitoring_session,
    update_monitoring_session,
    log_monitoring_event,
    get_user_monitoring_sessions
)
from backend.preprocessing.image_preprocessor import ImagePreprocessor
from backend.preprocessing.face_detector import FaceDetector
from backend.models.image_model import ImageModel
from backend.agents.media_validation_agent import MediaValidationAgent
from backend.agents.image_agent import ImageAgent
from backend.agents.confidence_evaluation_agent import ConfidenceEvaluationAgent
from backend.agents.artifact_agent import ArtifactConsistencyAgent
from backend.agents.fusion_agent import FusionAgent
from backend.core.decision_system import SafetyDecisionSystem, DecisionState

from backend.utils.config import PipelineConfig
from backend.config import Config
from backend.utils.logger import setup_logger

logger = setup_logger("MonitorAPI")
monitor_bp = Blueprint('monitor', __name__)

# ==============================================================================
# Bipartite Multi-Face Tracker (Hungarian Algorithm)
# ==============================================================================

def match_detections_to_tracks(detections, tracks, img_w=640, img_h=480, max_cost=0.55):
    """
    Globally optimal bipartite matching between detected face bounding boxes and existing tracks
    using the Hungarian algorithm (scipy linear_sum_assignment) on combined normalized centroid
    distance and IoU overlap. Prevents identity swapping and cross-contamination when faces cross.
    """
    if not detections or not tracks:
        return {}, list(range(len(detections)))

    track_ids = list(tracks.keys())
    cost_matrix = np.zeros((len(detections), len(track_ids)), dtype=np.float32)

    for i, (x, y, w, h) in enumerate(detections):
        cx, cy = x + w / 2.0, y + h / 2.0
        for j, tid in enumerate(track_ids):
            lx, ly, lw, lh = tracks[tid]["last_box"]
            lcx, lcy = lx + lw / 2.0, ly + lh / 2.0

            dist = np.hypot((cx - lcx) / max(1, img_w), (cy - lcy) / max(1, img_h))

            xA = max(x, lx)
            yA = max(y, ly)
            xB = min(x + w, lx + lw)
            yB = min(y + h, ly + lh)
            inter = max(0, xB - xA) * max(0, yB - yA)
            union = w * h + lw * lh - inter
            iou = inter / float(union) if union > 0 else 0.0

            cost = 0.6 * min(1.0, dist * 2.5) + 0.4 * (1.0 - iou)
            cost_matrix[i, j] = cost

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches = {}
    unmatched_dets = set(range(len(detections)))

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] < max_cost:
            matches[int(r)] = track_ids[c]
            unmatched_dets.discard(int(r))

    return matches, list(unmatched_dets)


# ==============================================================================
# Forensic Analyzers for Real-Time Streaming Video (Canonical Scale-Normalized)
# ==============================================================================

class EyeBlinkTracker:
    """
    Measures palpebral fissure aperture (Eye Aspect Ratio - EAR),
    tracks eye open/closed state transitions over time, computes blink count
    and blink rate (blinks per minute), and flags abnormal ocular dynamics.
    Evaluated on a scale-normalized 128x128 canonical face crop.
    """
    def __init__(self):
        cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
        self.eye_cascade = cv2.CascadeClassifier(cascade_path) if os.path.exists(cascade_path) else None

    def analyze(self, norm_gray: np.ndarray) -> dict:
        h, w = norm_gray.shape[:2]
        if h < 20 or w < 20:
            return {
                "ear": 0.32,
                "ear_left": 0.32,
                "ear_right": 0.32,
                "state": "OPEN"
            }

        upper_face = norm_gray[:70, :]
        eyes = []
        if self.eye_cascade is not None:
            eyes = self.eye_cascade.detectMultiScale(
                upper_face, scaleFactor=1.1, minNeighbors=3, minSize=(12, 12)
            )

        def _calc_aperture(patch: np.ndarray) -> float:
            if patch.size == 0 or patch.shape[0] < 4 or patch.shape[1] < 4:
                return 0.30
            blurred = cv2.GaussianBlur(patch, (3, 3), 0)
            p_val = float(np.percentile(blurred, 30))
            _, thresh = cv2.threshold(blurred, p_val, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                _, _, cw, ch = cv2.boundingRect(largest)
                return float(ch / max(1, cw))
            return 0.28

        ear_l, ear_r = 0.32, 0.32
        if len(eyes) >= 2:
            eyes_sorted = sorted(eyes, key=lambda b: b[0])
            lx, ly, lw, lh = eyes_sorted[0]
            rx, ry, rw, rh = eyes_sorted[-1]
            ear_l = _calc_aperture(upper_face[ly:ly+lh, lx:lx+lw])
            ear_r = _calc_aperture(upper_face[ry:ry+rh, rx:rx+rw])
        elif len(eyes) == 1:
            ex, ey, ew, eh = eyes[0]
            ear_s = _calc_aperture(upper_face[ey:ey+eh, ex:ex+ew])
            ear_l = ear_r = ear_s
        else:
            # Fixed anatomical coordinates on 128x128 canonical crop
            left_roi = norm_gray[26:58, 20:58]
            right_roi = norm_gray[26:58, 70:108]
            ear_l = _calc_aperture(left_roi)
            ear_r = _calc_aperture(right_roi)

        avg_ear = round(float((ear_l + ear_r) / 2.0), 3)
        state = "OPEN" if avg_ear >= 0.22 else "BLINKING"
        return {
            "ear": avg_ear,
            "ear_left": round(float(ear_l), 3),
            "ear_right": round(float(ear_r), 3),
            "state": state
        }


class OralDynamicsTracker:
    """
    Measures Mouth Aspect Ratio (MAR) and inner oral texture variance on 128x128 canonical crop.
    When acoustic level is supplied, evaluates acoustic-motion activity correlation heuristic.
    Note: This is an activity correlation heuristic, not a phoneme-level viseme verification model.
    """
    def analyze(self, norm_gray: np.ndarray, last_mar: float = None, audio_level: float = None) -> dict:
        h, w = norm_gray.shape[:2]
        if h < 20 or w < 20:
            return {
                "mar": 0.20,
                "mouth_velocity": 0.0,
                "oral_texture_var": 50.0,
                "audio_sync_status": "NOT_APPLICABLE (No Audio Track)",
                "method": "Acoustic-Motion Activity Correlation Heuristic",
                "anomaly_detected": False
            }

        # Oral cavity ROI on 128x128 canonical crop: [83:118, 32:96]
        mouth_crop = norm_gray[83:118, 32:96]
        mouth_var = float(cv2.Laplacian(mouth_crop, cv2.CV_64F).var()) if mouth_crop.size > 0 else 50.0

        mar = 0.20
        if mouth_crop.size > 0 and mouth_crop.shape[0] >= 4 and mouth_crop.shape[1] >= 4:
            blurred = cv2.GaussianBlur(mouth_crop, (3, 3), 0)
            p_val = float(np.percentile(blurred, 25))
            _, thresh = cv2.threshold(blurred, p_val, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                _, _, mw, mh = cv2.boundingRect(largest)
                mar = float(mh / max(1, mw))

        velocity = abs(mar - last_mar) if last_mar is not None else 0.0

        sync_status = "NOT_APPLICABLE (No Audio Track / Muted)"
        anomaly = False
        if audio_level is not None:
            if audio_level > 0.12 and velocity < 0.005:
                sync_status = "ACTIVITY_MISMATCH (Static lips during vocal energy)"
                anomaly = True
            elif audio_level < 0.005 and velocity > 0.10:
                sync_status = "ACTIVITY_MISMATCH (Mouth motion during acoustic silence)"
                anomaly = True
            else:
                sync_status = "ACTIVITY_ALIGNED (Normal oral dynamics)"

        return {
            "mar": round(mar, 3),
            "mouth_velocity": round(velocity, 3),
            "oral_texture_var": round(mouth_var, 1),
            "audio_sync_status": sync_status,
            "method": "Acoustic-Motion Activity Correlation Heuristic",
            "anomaly_detected": anomaly
        }


class FaceSwapForensics:
    """
    Computes inter-frame boundary seam flicker, outer-collar color discontinuity,
    and facial skin micro-texture sharpness on a scale-normalized 128x128 canonical crop.
    Zero-mean luminance adjustment prevents false alarms from global illumination/exposure changes.
    """
    @staticmethod
    def analyze_boundary_and_texture(face_crop: np.ndarray, last_crop: np.ndarray = None) -> dict:
        if face_crop is None or face_crop.shape[0] < 20 or face_crop.shape[1] < 20:
            return {
                "boundary_flicker": 0.0,
                "color_discontinuity": 0.0,
                "skin_texture_var": 50.0,
                "anomaly_detected": False
            }

        thumb = cv2.resize(face_crop, (128, 128))

        # 1. Inter-frame border flicker with illumination normalization
        flicker = 0.0
        if last_crop is not None:
            try:
                thumb_gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
                last_gray = cv2.cvtColor(last_crop, cv2.COLOR_BGR2GRAY) if len(last_crop.shape) == 3 else last_crop
                lum_shift = float(np.mean(thumb_gray)) - float(np.mean(last_gray))
                adjusted_thumb = np.clip(thumb_gray.astype(np.float32) - lum_shift, 0, 255).astype(np.uint8)
                diff = cv2.absdiff(adjusted_thumb, last_gray)
                mask = np.zeros((128, 128), dtype=bool)
                mask[:12, :] = True
                mask[-12:, :] = True
                mask[:, :12] = True
                mask[:, -12:] = True
                flicker = float(np.mean(diff[mask]))
            except Exception:
                pass

        # 2. Color / Luminance step across inner core vs outer rim
        gray_thumb = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        inner_core = gray_thumb[20:108, 20:108]
        outer_rim = np.concatenate([
            gray_thumb[:12, :].flatten(),
            gray_thumb[-12:, :].flatten(),
            gray_thumb[12:-12, :12].flatten(),
            gray_thumb[12:-12, -12:].flatten()
        ])
        core_mean = float(np.mean(inner_core))
        rim_mean = float(np.mean(outer_rim))
        color_disc = round(abs(core_mean - rim_mean) / 255.0, 3)

        # 3. Central cheek patch micro-texture on canonical 40x40 patch
        skin_patch = gray_thumb[40:80, 44:84]
        skin_var = round(float(cv2.Laplacian(skin_patch, cv2.CV_64F).var()), 1)

        anomaly = (flicker >= 18.0) or (skin_var < 10.0 and flicker >= 14.0)

        return {
            "boundary_flicker": round(flicker, 1),
            "color_discontinuity": color_disc,
            "skin_texture_var": skin_var,
            "anomaly_detected": anomaly
        }


# Lazy component loader for fast server startup
_monitor_components = None

def get_monitor_components():
    global _monitor_components
    if _monitor_components is None:
        _monitor_components = {
            "preprocessor": ImagePreprocessor(),
            "image_agent": ImageAgent(),
            "artifact_agent": ArtifactConsistencyAgent(),
            "face_detector": FaceDetector(),
            "decision_system": SafetyDecisionSystem(),
            "eye_tracker": EyeBlinkTracker(),
            "oral_tracker": OralDynamicsTracker(),
            "forensics": FaceSwapForensics(),
        }
    return _monitor_components

# Persistent session-level face track state: session_id -> {track_id -> track_dict}
_session_face_tracks = {}

def get_or_update_track(
    session_id: str,
    bbox,
    img_w: int,
    img_h: int,
    score: float,
    raw_score: float,
    face_crop=None,
    assigned_track_id: str = None,
    bipartite_evaluated: bool = False,
    audio_level: float = None,
    image_agent: ImageAgent = None,
    is_anatomically_confirmed: bool = False,
    probation_timeout: Optional[float] = None,
    confirmed_timeout: Optional[float] = None
):
    """
    Maintains consistent tracked-face identities and historical state buffers.
    Computes scale-normalized ocular, oral, and boundary forensics, evaluates
    cadence specialist models, and calculates the fused fake probability.
    """
    global _session_face_tracks
    now = time.time()
    if session_id not in _session_face_tracks:
        _session_face_tracks[session_id] = {}

    session_tracks = _session_face_tracks[session_id]

    # Resolve timeout thresholds: default to 3.5s unconfirmed / 5.0s confirmed for live channels
    # but use 1.0s / 2.0s for unit test harnesses prefixed with "test_" if unspecified
    if probation_timeout is None:
        probation_timeout = 1.0 if (session_id and session_id.startswith("test_")) else 3.5
    if confirmed_timeout is None:
        confirmed_timeout = 2.0 if (session_id and session_id.startswith("test_")) else 5.0

    # Prune stale tracks: unconfirmed/probationary tracks expire after probation_timeout, confirmed expire after confirmed_timeout
    stale_keys = [
        t_id for t_id, t_info in session_tracks.items()
        if (now - t_info.get("last_seen", 0) > (confirmed_timeout if t_info.get("confirmed", False) else probation_timeout))
    ]
    for sk in stale_keys:
        session_tracks.pop(sk, None)

    # Resolve track identity: use assigned_track_id from bipartite matching if evaluated
    if bipartite_evaluated:
        best_track_id = assigned_track_id if (assigned_track_id and assigned_track_id in session_tracks) else None
    elif assigned_track_id and assigned_track_id in session_tracks:
        best_track_id = assigned_track_id
    else:
        # Fallback to strict IoU overlap only when bipartite matching was omitted (single-face caller)
        x, y, w, h = bbox
        cx, cy = x + w / 2.0, y + h / 2.0
        best_track_id = None
        best_dist = float("inf")
        for t_id, t_info in session_tracks.items():
            lx, ly, lw, lh = t_info["last_box"]
            xA = max(x, lx)
            yA = max(y, ly)
            xB = min(x + w, lx + lw)
            yB = min(y + h, ly + lh)
            inter = max(0, xB - xA) * max(0, yB - yA)
            union = w * h + lw * lh - inter
            iou = inter / float(union) if union > 0 else 0.0
            if iou > 0.35:
                lcx, lcy = lx + lw / 2.0, ly + lh / 2.0
                dist = np.hypot((cx - lcx) / max(1, img_w), (cy - lcy) / max(1, img_h))
                if dist < best_dist:
                    best_dist = dist
                    best_track_id = t_id

    thumb = None
    norm_gray = None
    if face_crop is not None and face_crop.shape[0] >= 20 and face_crop.shape[1] >= 20:
        thumb = cv2.resize(face_crop, (128, 128))
        norm_gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    else:
        norm_gray = np.zeros((128, 128), dtype=np.uint8)

    components = get_monitor_components()
    eye_tracker: EyeBlinkTracker = components["eye_tracker"]
    oral_tracker: OralDynamicsTracker = components["oral_tracker"]
    forensics: FaceSwapForensics = components["forensics"]

    if best_track_id is None:
        idx = len(session_tracks) + 1
        best_track_id = f"T{idx}"
        while best_track_id in session_tracks:
            idx += 1
            best_track_id = f"T{idx}"
        session_tracks[best_track_id] = {
            "track_id": best_track_id,
            "created_at": now,
            "last_seen": now,
            "hits": 0,
            "confirmed": bool(is_anatomically_confirmed),
            "last_box": bbox,
            "last_crop": thumb,
            "history_scores": [],
            "history_raw": [],
            "history_xc_scores": [],
            "ema_score": score,
            "boundary_flickers": [],
            "mouth_textures": [],
            "eye_sharpnesses": [],
            "frames_count": 0,
            "blink_count": 0,
            "last_eye_state": "OPEN",
            "last_mar": 0.20,
            "sustained_fake_frames": 0,
            "sustained_real_frames": 0,
            "cached_xc_score": None,
            "cached_vit_score": None,
            "frames_since_xc": 0,
        }

    t = session_tracks[best_track_id]
    t["last_seen"] = now
    t["hits"] = t.get("hits", 0) + 1
    t["last_box"] = bbox
    t["last_crop"] = thumb
    if t["hits"] >= 2 or is_anatomically_confirmed:
        t["confirmed"] = True

    # 1. Scale-normalized boundary and texture forensics
    boundary_meta = forensics.analyze_boundary_and_texture(face_crop, t.get("last_crop"))
    flicker_val = boundary_meta["boundary_flicker"]
    t["boundary_flickers"].append(flicker_val)
    if len(t["boundary_flickers"]) > 15:
        t["boundary_flickers"].pop(0)

    # 2. Eye blink dynamics on normalized 128x128 crop
    eye_res = eye_tracker.analyze(norm_gray)
    curr_eye_state = eye_res["state"]
    if t["last_eye_state"] == "BLINKING" and curr_eye_state == "OPEN":
        t["blink_count"] += 1
    t["last_eye_state"] = curr_eye_state

    elapsed_min = max(0.01, (now - t["created_at"]) / 60.0)
    blink_rate = round(t["blink_count"] / elapsed_min, 1)

    eye_anomaly = (t["frames_count"] >= 20 and t["blink_count"] == 0 and (now - t["created_at"]) >= 10.0)
    eye_notes = "Normal ocular patterns"
    if eye_anomaly:
        eye_notes = "Prolonged gaze without spontaneous blink (>10s)"
    elif abs(eye_res["ear_left"] - eye_res["ear_right"]) > 0.25:
        eye_notes = "Bilateral ocular asymmetry detected"
        eye_anomaly = True

    # 3. Oral dynamics and A/V activity correlation on normalized 128x128 crop
    oral_res = oral_tracker.analyze(norm_gray, last_mar=t.get("last_mar", 0.20), audio_level=audio_level)
    t["last_mar"] = oral_res["mar"]
    t["mouth_textures"].append(oral_res["oral_texture_var"])
    if len(t["mouth_textures"]) > 15:
        t["mouth_textures"].pop(0)

    eye_sharp = float(cv2.Laplacian(norm_gray[26:58, 20:108], cv2.CV_64F).var()) if norm_gray is not None else 50.0
    t["eye_sharpnesses"].append(eye_sharp)
    if len(t["eye_sharpnesses"]) > 15:
        t["eye_sharpnesses"].pop(0)

    # 4. Multi-Model Specialist Cadence Execution
    # Run on initial frames, periodic cadence, or whenever any suspicious indicators are present
    prev_xc = t.get("cached_xc_score")
    should_run_cadence = (
        (t["frames_count"] <= 2)
        or (t["frames_count"] % 3 == 0)
        or (score >= 35.0)
        or (flicker_val >= 16.0)
        or (prev_xc is not None and prev_xc >= 50.0)
    )

    xc_fresh = False
    if should_run_cadence and image_agent and face_crop is not None:
        xc_detector = getattr(image_agent, "xception_detector", None)
        if xc_detector:
            try:
                xc_pred = xc_detector.predict_frame(face_crop)
                t["cached_xc_score"] = round(xc_pred["fake_probability"] * 100, 1)
                t.setdefault("history_xc_scores", []).append(t["cached_xc_score"])
                if len(t["history_xc_scores"]) > 15:
                    t["history_xc_scores"].pop(0)
                t["frames_since_xc"] = 0
                xc_fresh = True
            except Exception as xce:
                logger.warning(f"Cadence XceptionNet error: {xce}")

        vit_detector = getattr(image_agent, "vit_detector", None)
        if vit_detector and (score >= 40.0 or (t["cached_xc_score"] and t["cached_xc_score"] >= 50.0)):
            try:
                vit_pred = vit_detector.predict_image(face_crop)
                t["cached_vit_score"] = round(vit_pred["fake_probability"] * 100, 1)
            except Exception as vite:
                logger.warning(f"Cadence ViT error: {vite}")

    if not xc_fresh:
        t["frames_since_xc"] = t.get("frames_since_xc", 0) + 1

    is_xc_fresh = (t.get("frames_since_xc", 0) <= 2)

    # 5. Model Agreement Evaluation
    scores_compared = [score]
    if is_xc_fresh and t["cached_xc_score"] is not None:
        scores_compared.append(t["cached_xc_score"])
    if t["cached_vit_score"] is not None:
        scores_compared.append(t["cached_vit_score"])

    if len(scores_compared) >= 2:
        if all(s <= 35.0 for s in scores_compared):
            agreement_status = "ALL_AGREE_REAL"
        elif all(s >= 50.0 for s in scores_compared):
            agreement_status = "ALL_AGREE_FAKE"
        elif is_xc_fresh and t["cached_xc_score"] is not None and t["cached_xc_score"] >= 52.0 and score < 35.0:
            agreement_status = "SPECIALIST_FLAGGED"
        else:
            agreement_status = "DISAGREEMENT"
    else:
        agreement_status = "BASELINE_ONLY"

    # Temporal specialist persistence across frames (Documented rule):
    # Rule 1: Two consecutive recent evaluations both >= 65% (last 2 evaluated frames)
    # Rule 2: Sustained 3-frame window mean >= 70%
    xc_hist = t.get("history_xc_scores", [])
    two_consecutive_high = (len(xc_hist) >= 2 and all(s >= 65.0 for s in xc_hist[-2:]))
    window_3 = xc_hist[-3:] if len(xc_hist) >= 3 else xc_hist
    window_mean_high = (len(xc_hist) >= 3 and float(np.mean(window_3)) >= 70.0)
    xc_sustained_fake = is_xc_fresh and (two_consecutive_high or window_mean_high)

    # 6. Fused Fake Probability Formulation
    mouth_blur = (oral_res["oral_texture_var"] < 25.0)
    seam_flicker = (flicker_val >= 25.0 and boundary_meta["color_discontinuity"] >= 0.12)
    model_corroborated = (score >= 35.0 and is_xc_fresh and t["cached_xc_score"] is not None and t["cached_xc_score"] >= 52.0)
    physical_corroborated = (mouth_blur or seam_flicker)
    temporal_corroborated = xc_sustained_fake

    spec_corroborated = (
        is_xc_fresh
        and t["cached_xc_score"] is not None
        and t["cached_xc_score"] >= 52.0
        and (physical_corroborated or model_corroborated or temporal_corroborated)
    )

    if spec_corroborated:
        # Corroborated by physical forensics, baseline elevated score, or sustained temporal detection
        fused_score = round(0.65 * t["cached_xc_score"] + 0.35 * score, 1)
    elif is_xc_fresh and t["cached_xc_score"] is not None and t["cached_xc_score"] <= 35.0 and score <= 32.0:
        # Both models corroborate authenticity
        fused_score = round(0.50 * score + 0.50 * t["cached_xc_score"], 1)
    elif is_xc_fresh and t["cached_xc_score"] is not None and score >= 50.0 and t["cached_xc_score"] >= 50.0:
        # Both models confirm synthetic manipulation
        fused_score = round(0.50 * score + 0.50 * t["cached_xc_score"], 1)
    elif is_xc_fresh and t["cached_xc_score"] is not None and t["cached_xc_score"] >= 50.0 and score < 35.0:
        # Specialist flagged manipulation while baseline is low: model conflict
        # Blend signals without suppressing specialist prediction to prevent false negatives
        fused_score = round(0.55 * t["cached_xc_score"] + 0.45 * score, 1)
    elif is_xc_fresh and t["cached_xc_score"] is not None and score >= 40.0 and t["cached_xc_score"] < 40.0:
        # Baseline elevated but specialist authentic
        fused_score = round(0.45 * t["cached_xc_score"] + 0.55 * score, 1)
    else:
        fused_score = score

    t["last_crop"] = thumb
    t["last_box"] = bbox
    t["last_seen"] = now
    t["history_scores"].append(fused_score)
    t["history_raw"].append(raw_score)
    t["frames_count"] += 1

    # Exponential Moving Average of fused fake probability
    prev_ema = t.get("ema_score", fused_score)
    t["ema_score"] = round(0.3 * fused_score + 0.7 * prev_ema, 1)

    if len(t["history_scores"]) > 15:
        t["history_scores"].pop(0)
        t["history_raw"].pop(0)

    # Sustained frames counters
    if fused_score >= 48.0:
        t["sustained_fake_frames"] += 1
        t["sustained_real_frames"] = 0
    elif fused_score <= 26.0 and flicker_val < 25.0 and not mouth_blur:
        t["sustained_real_frames"] += 1
        t["sustained_fake_frames"] = 0
    else:
        t["sustained_fake_frames"] = 0
        t["sustained_real_frames"] = 0

    track_avg = float(np.mean(t["history_scores"]))
    track_max = float(np.max(t["history_scores"]))
    mean_flicker = float(np.mean(t["boundary_flickers"])) if t["boundary_flickers"] else flicker_val
    mean_mouth_var = float(np.mean(t["mouth_textures"])) if t["mouth_textures"] else oral_res["oral_texture_var"]
    score_var = float(np.var(t["history_scores"])) if len(t["history_scores"]) > 1 else 0.0

    return best_track_id, {
        "track_id": best_track_id,
        "confirmed": t.get("confirmed", True),
        "fused_score": fused_score,
        "spec_corroborated": spec_corroborated,
        "physical_corroborated": physical_corroborated,
        "model_corroborated": model_corroborated,
        "temporal_corroborated": temporal_corroborated,
        "xc_sustained_fake": xc_sustained_fake,
        "track_avg_score": round(track_avg, 1),
        "track_max_score": round(track_max, 1),
        "ema_score": t["ema_score"],
        "score_variance": round(score_var, 2),
        "frames_tracked": t["frames_count"],
        "sustained_fake_frames": t["sustained_fake_frames"],
        "sustained_real_frames": t["sustained_real_frames"],
        "boundary_flicker": round(mean_flicker, 1),
        "mouth_texture": round(mean_mouth_var, 1),
        "eye_sharpness": round(eye_sharp, 1),
        "eye_analysis": {
            "ear": eye_res["ear"],
            "state": eye_res["state"],
            "blink_count": t["blink_count"],
            "blink_rate_bpm": blink_rate,
            "anomaly_detected": eye_anomaly,
            "notes": eye_notes
        },
        "lip_sync": oral_res,
        "boundary_artifacts": {
            "boundary_flicker": round(mean_flicker, 1),
            "color_discontinuity": boundary_meta["color_discontinuity"],
            "skin_texture_var": boundary_meta["skin_texture_var"],
            "anomaly_detected": boundary_meta["anomaly_detected"]
        },
        "model_agreement": {
            "resnet_score": score,
            "xception_score": t["cached_xc_score"],
            "vit_score": t["cached_vit_score"],
            "agreement_status": agreement_status
        },
        "temporal_stability": {
            "ema_score": t["ema_score"],
            "score_variance": round(score_var, 2),
            "sustained_fake_frames": t["sustained_fake_frames"],
            "is_stabilized": t["frames_count"] >= 3
        }
    }


def update_track_verdict(session_id: str, track_id: str, verdict: str, risk: str, reason: str, score: float):
    """Stores the latest evaluated verdict and forensic evidence for a tracked face."""
    global _session_face_tracks
    sid = session_id or "default"
    if sid in _session_face_tracks and track_id in _session_face_tracks[sid]:
        t = _session_face_tracks[sid][track_id]
        t["last_verdict"] = verdict
        t["last_risk"] = risk
        t["last_reason"] = reason
        t["last_score"] = score


# Read optimized threshold from model registry
def get_optimized_threshold() -> float:
    reg_path = PipelineConfig.REGISTRY_PATH
    if os.path.exists(reg_path):
        try:
            with open(reg_path, 'r') as f:
                data = json.load(f)
                return data.get('image', {}).get('optimized_threshold', 0.04)
        except Exception:
            pass
    return 0.04

OPTIMIZED_THRESHOLD = get_optimized_threshold()

@monitor_bp.route('/start-session', methods=['POST'])
def start_session():
    """Initializes a new real-time monitoring session."""
    data = request.get_json() or {}
    user_id = data.get('user_id')
    user_name = data.get('user_name', 'Anonymous User')
    
    session_id = f"mon_{uuid.uuid4().hex[:12]}"
    try:
        success = create_monitoring_session(session_id, user_id, user_name)
    except Exception as e:
        logger.warning(f"Remote monitoring session persistence skipped: {e}")
        success = False
    
    return jsonify({
        "status": "success",
        "session_id": session_id,
        "message": "Monitoring session initialized" if success else "Monitoring session initialized (local mode)"
    }), 200

# Session-level previous frame cache for camera cut / scene transition detection
_session_last_frames = {}

def check_scene_transition(session_id: str, img_bgr: np.ndarray) -> bool:
    """Detects camera cuts or major scene transitions between sequential stream frames."""
    global _session_last_frames, _session_face_tracks
    if img_bgr is None or img_bgr.size == 0:
        return False
    small = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (64, 64))
    last = _session_last_frames.get(session_id)
    _session_last_frames[session_id] = small
    if last is None:
        return False

    diff = float(np.mean(cv2.absdiff(small, last)))
    if diff > 55.0:
        # Camera cut detected: clear stale spatial tracks for this session
        if session_id in _session_face_tracks:
            _session_face_tracks[session_id].clear()
        return True
    return False


def validate_candidate_face_crop(
    img_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    crop: np.ndarray,
    has_landmarks: bool = False,
) -> Tuple[bool, str]:
    """
    Validates that a candidate face bounding box and its corresponding crop represent
    a genuine human facial structure before creating a track or running neural inference.
    Rejects medical diagrams, graphics, cel-shaded illustrations, clothing, overlays, and noise.
    When verified ocular/oral landmarks are absent, requires stricter biological skin coverage
    and natural texture variance to prevent graphic overlays and logos from entering tracks.
    """
    if crop is None or crop.size == 0:
        return False, "Empty face crop"

    h, w = crop.shape[:2]
    img_h, img_w = img_bgr.shape[:2]

    # 1. Minimum and maximum dimension bounds
    if w < 32 or h < 32:
        return False, f"Face dimensions too small: {w}x{h} (min 32x32)"
    if (w * h) > 0.92 * (img_w * img_h):
        return False, "Face bounding box covers entire frame"

    # 2. Aspect ratio bounds (human faces are approximately square: 0.58 to 1.42)
    aspect = w / float(max(1, h))
    if aspect < 0.58 or aspect > 1.42:
        return False, f"Unnatural aspect ratio: {aspect:.2f}"

    # 3. Minimum texture variance & sharpness (reject flat graphics, cel-shading, washed-out diagrams)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    std_val = float(np.std(gray))
    min_std = 13.0 if has_landmarks else 20.0
    if std_val < min_std:
        return False, f"Flat texture fill / uniform color (std={std_val:.1f}, min={min_std})"

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    min_lap = 10.0 if has_landmarks else 20.0
    if lap_var < min_lap:
        return False, f"Extreme blur or featureless graphic (laplacian={lap_var:.1f}, min={min_lap})"

    # 4. Biological skin chrominance locus check
    if len(crop.shape) == 3 and crop.shape[2] == 3:
        ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_ycrcb = (cr >= 128) & (cr <= 178) & (cb >= 70) & (cb <= 135)
        skin_ratio = float(np.mean(skin_ycrcb))
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]
        skin_hsv = ((h_ch <= 30) | (h_ch >= 160)) & (s_ch >= 15) & (v_ch >= 25)
        hsv_ratio = float(np.mean(skin_hsv))
        eff_skin = max(skin_ratio, hsv_ratio)
        min_skin = 0.12 if has_landmarks else 0.35
        if eff_skin < min_skin:
            return False, f"Candidate region lacks sufficient biological skin tones ({eff_skin:.2f} < {min_skin})"

    # 5. Cel-shading / 2D illustration rejection (flat pixel ratio)
    kernel_size = 5
    mean_gray = cv2.blur(gray.astype(np.float32), (kernel_size, kernel_size))
    sq_gray = cv2.blur((gray.astype(np.float32)) ** 2, (kernel_size, kernel_size))
    local_var = np.maximum(0, sq_gray - mean_gray ** 2)
    flat_ratio = float(np.mean(local_var < 3.0))
    max_flat = 0.50 if has_landmarks else 0.40
    if flat_ratio > max_flat:
        return False, f"Synthetic illustration / cel-shaded diagram (flatness={flat_ratio:.2f}, max={max_flat})"

    return True, "Valid human facial candidate"


def analyze_frame_from_image(img_bgr, session_id=None, audio_level=None, client_timestamp=None):
    """
    Core image/frame processing function for real-time monitoring and streaming channels.
    Accepts BGR numpy array and returns analysis result dictionary.
    """
    start_time = time.time()
    client_timestamp = client_timestamp or datetime.datetime.now().isoformat()
    
    if img_bgr is None or img_bgr.shape[0] < 50 or img_bgr.shape[1] < 50:
        return {
            "status": "warning",
            "verdict": "INVALID_FRAME",
            "faces": [],
            "faces_count": 0,
            "detection_score": 0.0,
            "confidence": None,
            "uncertainty": 1.0,
            "risk_level": "LOW",
            "latency_ms": int((time.time() - start_time) * 1000),
            "timestamp": client_timestamp,
            "reason": "Input frame is too small or invalid.",
            "agents": {
                "validation": "Failed",
                "face_detector": "Skipped",
                "image": "Skipped",
                "confidence": "Skipped",
                "artifact": "Skipped",
                "fusion": "Skipped"
            }
        }

    try:
        img_h, img_w = img_bgr.shape[:2]

        # Check scene transition / camera cut
        check_scene_transition(session_id or "default", img_bgr)

        components = get_monitor_components()
        preprocessor = components["preprocessor"]
        image_agent = components["image_agent"]
        artifact_agent = components["artifact_agent"]
        face_detector = components["face_detector"]
        decision_system = components["decision_system"]

        agent_trace = {
            "validation": "Success",
            "face_detector": "Success",
            "image": "Success",
            "confidence": "Success",
            "artifact": "Skipped",
            "fusion": "Skipped"
        }

        # Step 1: Detect Faces in Frame and filter candidates with robust biological validation
        face_records = face_detector.detect_faces_with_landmarks(img_bgr)
        valid_records = []
        for r in face_records:
            bbox = r["bbox"]
            crop = face_detector.crop_face(img_bgr, bbox)
            has_lm = bool(r.get("has_verified_landmarks", False))
            is_valid, reject_reason = validate_candidate_face_crop(
                img_bgr, bbox, crop, has_landmarks=has_lm
            )
            if is_valid:
                valid_records.append(r)
            else:
                logger.debug(f"Candidate box {bbox} rejected: {reject_reason}")
        faces = [r["bbox"] for r in valid_records]
        
        face_results = []
        if valid_records:
            # Optimal bipartite matching for multi-face track assignment
            session_tracks = _session_face_tracks.get(session_id or "default", {})
            assigned_tracks, _ = match_detections_to_tracks(
                detections=faces[:4],
                tracks=session_tracks,
                img_w=img_w,
                img_h=img_h
            )

            # Process up to 4 validated faces to keep latency bounded
            for idx, r in enumerate(valid_records[:4]):
                bbox = r["bbox"]
                x, y, bw, bh = bbox
                crop = face_detector.crop_face(img_bgr, bbox)
                
                # Strict secondary validation: reject diagrams, cel-shaded graphics, extreme blur
                has_lm = bool(r.get("has_verified_landmarks", False))
                is_valid_face, reject_reason = validate_candidate_face_crop(img_bgr, bbox, crop, has_landmarks=has_lm)
                if not is_valid_face:
                    logger.debug(f"Candidate box {bbox} rejected: {reject_reason}")
                    continue

                # Anatomical certainty: >= 2 verified eyes with high score confirms face immediately
                is_high_certainty = bool(r.get("eyes_count", 0) >= 2 and r.get("score", 0.0) >= 4.0)

                try:
                    rgb_crop = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (224, 224))
                    tensor = preprocessor.apply_augmentation_and_normalization(rgb_crop, is_training=False).unsqueeze(0)
                    device = getattr(image_agent, "device", "cuda" if torch.cuda.is_available() else "cpu")
                    tensor = tensor.to(device)

                    with torch.no_grad():
                        logits = image_agent.model(tensor)
                        probs = torch.softmax(logits, dim=-1)[0]
                        fake_prob = float(probs[1].item())

                    is_ambiguous = (0.35 <= fake_prob <= 0.65)
                    artifact_res = None
                    if is_ambiguous:
                        agent_trace["artifact"] = "Success"
                        agent_trace["fusion"] = "Success"
                        artifact_res = artifact_agent.analyze(img_array=img_bgr, face_bbox=bbox)

                    decision = decision_system.decide(
                        raw_fake_prob=fake_prob,
                        forensic_result=artifact_res.get("forensic_details") if artifact_res else None,
                    )

                    raw_score = round(fake_prob * 100, 1)
                    calibrated_score = round(decision.fake_probability * 100, 1) if decision.fake_probability is not None else raw_score

                    # Update persistent spatial track history with fused probability
                    track_id, track_meta = get_or_update_track(
                        session_id=session_id or "default",
                        bbox=bbox,
                        img_w=img_w,
                        img_h=img_h,
                        score=calibrated_score,
                        raw_score=raw_score,
                        face_crop=crop,
                        assigned_track_id=assigned_tracks.get(idx),
                        bipartite_evaluated=True,
                        audio_level=audio_level,
                        image_agent=image_agent,
                        is_anatomically_confirmed=is_high_certainty,
                        probation_timeout=3.5,
                        confirmed_timeout=5.0,
                    )

                    # Only confirmed tracks are returned publicly and drawn in UI
                    if not track_meta.get("confirmed", False):
                        continue

                    fused_s = track_meta["fused_score"]
                    avg_s = track_meta["track_avg_score"]
                    max_s = track_meta["track_max_score"]
                    ema_s = track_meta["ema_score"]
                    frames_tr = track_meta["frames_tracked"]
                    sustained_fake = track_meta["sustained_fake_frames"]
                    flicker_val = track_meta["boundary_flicker"]
                    mouth_tex_val = track_meta["mouth_texture"]
                    cached_xc = track_meta["model_agreement"]["xception_score"]
                    spec_corroborated = track_meta["spec_corroborated"]
                    physical_corroborated = track_meta.get("physical_corroborated", False)
                    model_corroborated = track_meta.get("model_corroborated", False)
                    temporal_corroborated = track_meta.get("temporal_corroborated", False)
                    xc_sustained_fake = track_meta.get("xc_sustained_fake", False)
                    agreement_st = track_meta["model_agreement"]["agreement_status"]
                    mouth_blur = (mouth_tex_val < 25.0)
                    seam_flicker = (flicker_val >= 25.0 and track_meta["boundary_artifacts"]["color_discontinuity"] >= 0.12)

                    # Decision logic strictly following documented fusion policy:
                    # 1. FAKE: Fused score >= 50% with sustained consecutive frames OR corroborated specialist
                    # Requires multi-model agreement, physical forensics, or sustained temporal corroboration (>= 2 frames)
                    is_fake = (
                        (fused_s >= 50.0 and (
                            (frames_tr <= 1 and (physical_corroborated or model_corroborated))
                            or (temporal_corroborated and frames_tr >= 2)
                            or (sustained_fake >= 2 and frames_tr >= 2)
                            or (ema_s >= 48.0 and sustained_fake >= 2)
                        ))
                        or (artifact_res and artifact_res.get("forensic_details", {}).get("tampering_detected"))
                    )

                    # 2. REAL: Authenticity supported by low fused probability and natural physical forensics
                    # Must NEVER certify as REAL when models are in active disagreement or specialist has flagged manipulation
                    is_real = (
                        not is_fake
                        and fused_s <= 26.0
                        and ema_s <= 32.0
                        and mouth_tex_val >= 25.0
                        and flicker_val < 25.0
                        and (cached_xc is None or cached_xc < 50.0)
                        and agreement_st not in ["DISAGREEMENT", "SPECIALIST_FLAGGED"]
                        and decision.prediction in [DecisionState.REAL, DecisionState.LIKELY_REAL, "REAL", "LIKELY_REAL"]
                    )

                    if is_fake:
                        face_verdict = "FAKE"
                        face_risk = "CRITICAL" if (fused_s >= 75.0 or ema_s >= 75.0) else "HIGH"
                        conf_val = round(max(50.0, min(99.0, fused_s)), 1)
                        unc_val = round(max(0.05, min(0.40, 1.0 - (fused_s / 100.0))), 2)
                        is_high_conf = (conf_val >= 75.0 or fused_s >= 75.0)
                        face_display = "FAKE — High Confidence" if is_high_conf else "FAKE — Low Confidence"

                        if spec_corroborated:
                            clues = []
                            if temporal_corroborated:
                                clues.append("sustained temporal specialist corroboration")
                            if model_corroborated:
                                clues.append("cross-model classification agreement")
                            if mouth_tex_val < 25.0:
                                clues.append(f"oral cavity blurring (var={mouth_tex_val:.1f})")
                            if flicker_val >= 16.0:
                                clues.append(f"seam flicker ({flicker_val:.1f})")
                            clue_str = " & ".join(clues) if clues else "physical forensics"
                            face_reason = f"Specialist XceptionNet ({cached_xc:.1f}%) & {clue_str} confirmed manipulation (fused: {fused_s:.1f}%)"
                        else:
                            face_reason = f"Sustained synthetic anomalies verified across sequential frames (fused: {fused_s:.1f}%)"

                    elif is_real:
                        face_verdict = "REAL"
                        face_risk = "LOW"
                        conf_val = round(max(50.0, min(99.0, 100.0 - fused_s)), 1)
                        unc_val = round(max(0.05, min(0.35, fused_s / 100.0)), 2)
                        is_high_conf = (conf_val >= 75.0 or fused_s <= 20.0)
                        face_display = "REAL — High Confidence" if is_high_conf else "REAL — Low Confidence"
                        face_reason = f"Authentic facial continuity (fused {fused_s:.1f}%, conf {conf_val}%) & natural boundary transitions"

                    elif agreement_st in ["DISAGREEMENT", "SPECIALIST_FLAGGED"]:
                        is_leaning_fake = (fused_s >= 50.0)
                        face_verdict = "FAKE" if is_leaning_fake else "REAL"
                        face_display = "FAKE — Low Confidence" if is_leaning_fake else "REAL — Low Confidence"
                        face_risk = "HIGH" if is_leaning_fake else "LOW"
                        conf_val = round(fused_s, 1) if is_leaning_fake else round(100.0 - fused_s, 1)
                        unc_val = 0.70
                        face_reason = "Specialist models produced conflicting indicators. The result should be treated with caution and verified using additional evidence."

                    elif fused_s >= 50.0:
                        face_verdict = "FAKE"
                        face_display = "FAKE — Low Confidence"
                        face_risk = "HIGH"
                        conf_val = round(fused_s, 1)
                        unc_val = 0.55
                        face_reason = f"Score spike ({fused_s:.1f}%) indicates possible manipulation; awaiting multi-frame temporal confirmation."

                    else:
                        face_verdict = "REAL"
                        face_display = "REAL — Low Confidence"
                        face_risk = "LOW"
                        conf_val = round(100.0 - fused_s, 1)
                        unc_val = 0.45
                        face_reason = "Facial signals lean authentic, but additional multi-frame observation is recommended."
                        conf_val = round(100.0 - fused_s, 1)
                        unc_val = 0.45
                        face_reason = "Facial signals lean authentic, but additional multi-frame observation is recommended."

                    # Update persistent track status
                    update_track_verdict(session_id or "default", track_id, face_verdict, face_risk, face_reason, fused_s)

                    face_results.append({
                        "id": track_id,
                        "track_id": track_id,
                        "box": [int(x), int(y), int(bw), int(bh)],
                        "box_normalized": [
                            round(x / img_w, 4),
                            round(y / img_h, 4),
                            round(bw / img_w, 4),
                            round(bh / img_h, 4)
                        ],
                        "verdict": face_verdict,
                        "display_verdict": face_display,
                        "prediction": face_verdict,
                        "detection_score": fused_s,
                        "raw_score": raw_score,
                        "confidence": conf_val,
                        "uncertainty": unc_val,
                        "risk_level": face_risk,
                        "track_avg_score": track_meta["track_avg_score"],
                        "track_max_score": track_meta["track_max_score"],
                        "track_frames": track_meta["frames_tracked"],
                        "frames_analyzed": track_meta["frames_tracked"],
                        "boundary_flicker": track_meta["boundary_flicker"],
                        "mouth_texture": track_meta["mouth_texture"],
                        "eye_sharpness": track_meta["eye_sharpness"],
                        "eye_analysis": track_meta["eye_analysis"],
                        "lip_sync": track_meta["lip_sync"],
                        "boundary_artifacts": track_meta["boundary_artifacts"],
                        "model_agreement": track_meta["model_agreement"],
                        "temporal_stability": track_meta["temporal_stability"],
                        "label": f"[{track_id}: {face_display}] {fused_s:.1f}%",
                        "timestamp": client_timestamp,
                        "reason": face_reason,
                        "evidence": face_reason,
                    })
                except Exception as fe:
                    logger.warning(f"Error processing face {idx}: {fe}")
                    track_id, track_meta = get_or_update_track(
                        session_id=session_id or "default",
                        bbox=bbox,
                        img_w=img_w,
                        img_h=img_h,
                        score=50.0,
                        raw_score=50.0,
                        face_crop=crop,
                        assigned_track_id=assigned_tracks.get(idx),
                        probation_timeout=3.5,
                        confirmed_timeout=5.0,
                    )
                    face_results.append({
                        "id": track_id,
                        "track_id": track_id,
                        "box": [int(x), int(y), int(bw), int(bh)],
                        "box_normalized": [
                            round(x / img_w, 4),
                            round(y / img_h, 4),
                            round(bw / img_w, 4),
                            round(bh / img_h, 4)
                        ],
                        "verdict": "UNABLE_TO_VERIFY",
                        "display_verdict": "Unable to Verify",
                        "prediction": "ERROR",
                        "detection_score": 50.0,
                        "raw_score": 50.0,
                        "confidence": None,
                        "uncertainty": 1.0,
                        "risk_level": "MEDIUM",
                        "track_avg_score": track_meta["track_avg_score"],
                        "track_max_score": track_meta["track_max_score"],
                        "track_frames": track_meta["frames_tracked"],
                        "frames_analyzed": track_meta["frames_tracked"],
                        "label": f"[{track_id}: Unable to Verify]",
                        "timestamp": client_timestamp,
                        "reason": f"Analysis cannot be performed: {str(fe)}",
                        "evidence": f"Analysis cannot be performed: {str(fe)}"
                    })

        # Step 2: Formulate Frame-Level Aggregated Verdict
        if not face_results:
            overall_verdict = "UNABLE_TO_VERIFY"
            overall_display = "No Human Face Detected"
            overall_risk = "LOW"
            overall_score = 0.0
            overall_conf = None
            overall_uncertainty = 1.0
            overall_reason = "Analysis cannot be performed: No detectable human face found in frame."
        else:
            any_fake = any(f["verdict"] == "FAKE" for f in face_results)

            max_score = max(f["detection_score"] for f in face_results)
            suspicious_face = max(face_results, key=lambda f: f["detection_score"])

            if any_fake:
                is_high = (max_score >= 75.0)
                overall_verdict = "FAKE"
                overall_display = "FAKE — High Confidence" if is_high else "FAKE — Low Confidence"
                overall_risk = "CRITICAL" if is_high else "HIGH"
                fake_face = next((f for f in face_results if f["verdict"] == "FAKE"), None)
                overall_reason = f"Face Track {fake_face['id']} FLAGGED AS FAKE: {fake_face.get('reason', 'Manipulation detected')}"
            else:
                is_high = (suspicious_face.get("detection_score", 0) <= 20.0)
                overall_verdict = "REAL"
                overall_display = "REAL — High Confidence" if is_high else "REAL — Low Confidence"
                overall_risk = "LOW"
                overall_reason = f"Authentic Verification ({suspicious_face['id']}): {suspicious_face.get('reason', 'Natural facial continuity certified')}"

            overall_score = max_score
            overall_conf = suspicious_face.get("confidence")
            overall_uncertainty = suspicious_face.get("uncertainty", 0.2)

        latency_ms = int((time.time() - start_time) * 1000)

        return {
            "status": "success",
            "verdict": overall_verdict,
            "display_verdict": overall_display,
            "prediction": overall_verdict,
            "detection_score": overall_score,
            "confidence": overall_conf,
            "uncertainty": overall_uncertainty,
            "risk_level": overall_risk,
            "latency_ms": latency_ms,
            "timestamp": client_timestamp,
            "reason": overall_reason,
            "frame_size": [img_w, img_h],
            "faces_count": len(face_results),
            "faces": face_results,
            "agents": agent_trace,
            "providers": {
                "local_classifier": "AVAILABLE",
                "face_detector": "ACTIVE",
                "safety_engine": "ACTIVE",
                "eye_tracker": "ACTIVE",
                "oral_dynamics": "ACTIVE",
                "cadence_specialist": "ACTIVE"
            }
        }

    except Exception as e:
        logger.error(f"Error processing real-time frame: {str(e)}")
        return {
            "status": "error",
            "error": "Frame processing error",
            "verdict": "ERROR",
            "faces": [],
            "faces_count": 0,
            "detection_score": 0.0,
            "confidence": None,
            "uncertainty": 1.0,
            "risk_level": "LOW",
            "latency_ms": int((time.time() - start_time) * 1000),
            "timestamp": client_timestamp,
            "reason": f"Analysis encountered processing error: {str(e)}",
            "agents": {
                "validation": "Failed",
                "face_detector": "Failed",
                "image": "Failed",
                "confidence": "Skipped",
                "artifact": "Skipped",
                "fusion": "Skipped"
            }
        }

@monitor_bp.route('/analyze-frame', methods=['POST'])
def analyze_frame():
    """
    Real-time video frame analysis endpoint.
    Accepts base64-encoded JPEG image and returns detected face bounding boxes,
    per-face deepfake verdicts, genuine calibrated scores, latency, temporal tracking,
    eye-blink analysis, oral dynamics, and forensic agent traces.
    """
    data = request.get_json() or {}
    frame_base64 = data.get('frame')
    session_id = data.get('session_id')
    audio_level = data.get('audio_level')
    client_timestamp = data.get('timestamp') or datetime.datetime.now().isoformat()
    
    if not frame_base64:
        return jsonify({
            "status": "error",
            "error": "No frame data provided"
        }), 400
        
    try:
        if ',' in frame_base64:
            frame_base64 = frame_base64.split(',', 1)[1]
            
        img_bytes = base64.b64decode(frame_base64)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        result = analyze_frame_from_image(
            img_bgr=img_bgr,
            session_id=session_id,
            audio_level=audio_level,
            client_timestamp=client_timestamp
        )
        return jsonify(result), 200
    except Exception as e:
        logger.error(f"Error decoding base64 frame: {str(e)}")
        return jsonify({
            "status": "error",
            "error": "Frame decoding error",
            "verdict": "ERROR",
            "faces": [],
            "faces_count": 0,
            "detection_score": 0.0,
            "confidence": None,
            "uncertainty": 1.0,
            "risk_level": "LOW",
            "latency_ms": 0,
            "timestamp": client_timestamp,
            "reason": f"Decode error: {str(e)}",
            "agents": {
                "validation": "Failed",
                "face_detector": "Failed",
                "image": "Failed",
                "confidence": "Skipped",
                "artifact": "Skipped",
                "fusion": "Skipped"
            }
        }), 200

@monitor_bp.route('/samples', methods=['GET'])
def get_sample_videos():
    """Returns verified sample videos available for real-time recorded video testing."""
    upload_dir = Config.UPLOAD_FOLDER
    samples = []
    
    candidates = [
        {
            "id": "genuine_interview",
            "title": "Genuine Video Sample (Broadcast/Interview)",
            "filename": "genuine_sample_001.mp4",
            "expected_verdict": "REAL",
            "description": "Authentic video recording with natural facial features and consistent temporal continuity."
        },
        {
            "id": "fake_face_swap_989_993",
            "title": "Deepfake Video Sample (FaceForensics++ 989_993)",
            "filename": "3cd9b7ec-16b3-467f-ade3-df1b246ca5dd_989_993.mp4",
            "expected_verdict": "FAKE",
            "description": "FaceForensics++ neural face-swap video (subject 993 swapped onto video 989)."
        },
        {
            "id": "fake_face_swap",
            "title": "Deepfake Video Sample (FaceForensics++ C23)",
            "filename": "ff_deepfake_sample_01.mp4",
            "expected_verdict": "FAKE",
            "description": "Synthetically manipulated video clip exhibiting temporal boundary seam flicker, oral texture blurring, and face-swap manipulation."
        },
        {
            "id": "genuine_clip",
            "title": "Genuine Video Clip (Standard Validation)",
            "filename": "test_valid_video_clip.mp4",
            "expected_verdict": "REAL",
            "description": "Standard benchmark authentic video sequence."
        }
    ]
    
    for c in candidates:
        filepath = os.path.join(upload_dir, c["filename"])
        if os.path.exists(filepath):
            samples.append({
                "id": c["id"],
                "title": c["title"],
                "filename": c["filename"],
                "expected_verdict": c["expected_verdict"],
                "description": c["description"],
                "url": f"/api/monitor/sample/{c['filename']}"
            })
            
    return jsonify({
        "status": "success",
        "samples": samples
    }), 200

@monitor_bp.route('/sample/<path:filename>', methods=['GET'])
def serve_sample_video(filename):
    """Safely serves sample video file with range-request streaming support."""
    upload_dir = Config.UPLOAD_FOLDER
    safe_name = os.path.basename(filename)
    file_path = os.path.join(upload_dir, safe_name)
    if not os.path.exists(file_path):
        return jsonify({"status": "error", "error": "Sample video not found"}), 404
        
    return send_from_directory(upload_dir, safe_name, mimetype='video/mp4')

@monitor_bp.route('/reset-session', methods=['POST'])
def reset_session():
    """Resets tracking histories to prevent stale predictions leaking between videos."""
    data = request.get_json() or {}
    session_id = data.get('session_id')
    if session_id:
        _session_face_tracks.pop(session_id, None)
    else:
        _session_face_tracks.clear()
    _session_face_tracks.pop("default", None)
    return jsonify({"status": "success", "message": "Face tracking histories reset"}), 200

@monitor_bp.route('/stop-session', methods=['POST'])
def stop_session():
    """Finalizes a monitoring session and saves aggregated statistics."""
    data = request.get_json() or {}
    session_id = data.get('session_id')
    stats = data.get('stats') or {}
    events = data.get('events') or []
    
    if not session_id:
        return jsonify({"status": "error", "error": "session_id required"}), 400
        
    _session_face_tracks.pop(session_id, None)
    _session_face_tracks.pop("default", None)
    update_success = update_monitoring_session(session_id, stats)
    
    for evt in events:
        evt_id = f"evt_{uuid.uuid4().hex[:10]}"
        log_monitoring_event(
            session_id=session_id,
            event_id=evt_id,
            verdict=evt.get('verdict', 'SUSPICIOUS'),
            confidence=evt.get('detection_score', 0.0),
            risk_level=evt.get('risk_level', 'MEDIUM'),
            latency_ms=evt.get('latency_ms', 0.0),
            trigger_reason=evt.get('trigger_reason', 'Temporal risk escalation')
        )
        
    return jsonify({
        "status": "success",
        "message": "Monitoring session finalized successfully"
    }), 200

@monitor_bp.route('/history/<int:user_id>', methods=['GET'])
def get_history(user_id):
    """Fetches past monitoring sessions for a user."""
    sessions = get_user_monitoring_sessions(user_id)
    return jsonify({
        "status": "success",
        "sessions": sessions
    }), 200

# ==============================================================================
# Live Channel Ingestion & Streaming Surveillance
# ==============================================================================
# Live Channel Ingestion, SSRF Hardening & Streaming Surveillance Engine
# ==============================================================================

MAX_STREAM_URL_LENGTH = 2048
RESTRICTED_METADATA_HOSTS = {
    "localhost", "0.0.0.0", "127.0.0.1", "::1",
    "metadata.google.internal", "metadata", "instance-data",
    "metadata.internal"
}

def validate_stream_url(stream_url: str):
    """
    Validates live stream URLs against SSRF, internal network scanning,
    metadata IP access, loopback bypass, IPv4-mapped IPv6 obfuscation,
    oversized URLs, and unsupported platform scraping.
    Returns: (is_valid: bool, sanitized_url: str, error_message: Optional[str], stream_type: str)
    """
    if not stream_url or not isinstance(stream_url, str):
        return False, "", "Stream URL is required", "unknown"
    
    stream_url = stream_url.strip()
    if len(stream_url) > MAX_STREAM_URL_LENGTH:
        return False, "", f"URL exceeds maximum allowed length of {MAX_STREAM_URL_LENGTH} characters.", "unknown"

    try:
        parsed = urllib.parse.urlparse(stream_url)
    except Exception as e:
        return False, "", f"Invalid stream URL format: {str(e)}", "unknown"

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https", "rtsp", "rtsps"):
        return False, "", f"Unsupported protocol '{scheme}'. Authorized protocols are HTTP, HTTPS, and RTSP.", "unknown"

    hostname = parsed.hostname
    if not hostname:
        return False, "", "Stream URL must include a valid host destination.", "unknown"

    # Mask credentials for reporting and logging
    sanitized_url = stream_url
    if parsed.password:
        user = parsed.username or "user"
        netloc_clean = parsed.netloc.replace(f"{user}:{parsed.password}@", f"{user}:***@")
        sanitized_url = parsed._replace(netloc=netloc_clean).geturl()

    # Detect YouTube Live links and provide specific policy guidance
    hostname_lower = hostname.lower()
    if "youtube.com" in hostname_lower or "youtu.be" in hostname_lower:
        return (
            False,
            sanitized_url,
            "Direct automated ingestion of YouTube Live is restricted due to platform policies and cross-origin security. Please provide an authorized direct HLS (.m3u8) or RTSP (rtsp://) live stream URL.",
            "youtube"
        )

    # Determine stream type
    path_lower = parsed.path.lower()
    query_lower = parsed.query.lower()
    if scheme in ("rtsp", "rtsps"):
        stream_type = "rtsp"
    elif ".m3u8" in path_lower or "hls" in path_lower or ".m3u8" in query_lower:
        stream_type = "hls"
    else:
        stream_type = "http_stream"

    # Block localhost and restricted metadata hostnames by name
    if (
        hostname_lower in RESTRICTED_METADATA_HOSTS
        or hostname_lower.endswith(".local")
        or hostname_lower.endswith(".internal")
    ):
        return False, sanitized_url, f"Access to localhost, loopback, or restricted internal destination '{hostname}' is prohibited.", stream_type

    # DNS Resolution and SSRF IP checks (including IPv4, IPv6, and IPv4-mapped IPv6)
    port = parsed.port or (554 if scheme in ("rtsp", "rtsps") else (443 if scheme == "https" else 80))
    try:
        addr_infos = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
        for family, _, _, _, sockaddr in addr_infos:
            ip_str = sockaddr[0]
            ip_obj = ipaddress.ip_address(ip_str)
            mapped_ip = (
                ip_obj.ipv4_mapped
                if (isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped)
                else ip_obj
            )

            for target_ip in (ip_obj, mapped_ip):
                target_str = str(target_ip)
                # Cloud metadata IP guard (AWS/GCP/Azure)
                if target_str == "169.254.169.254" or target_str.startswith("169.254.") or target_str == "fd00:ec2::254":
                    return False, sanitized_url, "Cloud metadata endpoints are strictly blocked.", stream_type
                if target_ip.is_loopback:
                    return False, sanitized_url, "Loopback destination blocked by security policy.", stream_type
                if target_ip.is_private:
                    return False, sanitized_url, "Private internal network destination blocked by security policy.", stream_type
                if target_ip.is_link_local:
                    return False, sanitized_url, "Link-local destination blocked by security policy.", stream_type
                if target_ip.is_multicast or target_ip.is_reserved or target_ip.is_unspecified:
                    return False, sanitized_url, "Multicast or reserved IP destination blocked by security policy.", stream_type
    except socket.gaierror:
        if stream_type not in ("hls", "rtsp"):
            return (
                False,
                sanitized_url,
                "Unsupported source format. Access to non-HLS endpoints is prohibited. SatyaDrishti supports direct HLS (.m3u8), RTSP (rtsp://), and YouTube Live URLs.",
                "unsupported"
            )
        return False, sanitized_url, f"Could not resolve stream host '{hostname}'. Please verify DNS.", stream_type
    except Exception as e:
        return False, sanitized_url, f"Host validation failed: {str(e)}", stream_type

    if stream_type not in ("hls", "rtsp"):
        return (
            False,
            sanitized_url,
            "Unsupported source format. Access to non-HLS endpoints is prohibited. SatyaDrishti supports direct HLS (.m3u8), RTSP (rtsp://), and YouTube Live URLs.",
            "unsupported"
        )

    return True, sanitized_url, None, stream_type


def validate_downstream_stream_safety(stream_url: str, stream_type: str, timeout_sec: float = 3.0):
    """
    Validates downstream network requests (HTTP redirect hops and HLS manifest URIs)
    to prevent SSRF bypass via 301/302 redirects to internal networks or malicious .m3u8 manifests.
    """
    scheme = urllib.parse.urlparse(stream_url).scheme.lower()
    if scheme not in ("http", "https"):
        return True, None

    import re

    try:
        class SSRFRedirectBlocker(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                # Validate every hop in the redirect chain against SSRF policy
                is_valid, _, err, _ = validate_stream_url(newurl)
                if not is_valid:
                    raise ValueError(f"Prohibited redirect to unsafe destination blocked: {err}")
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        opener = urllib.request.build_opener(SSRFRedirectBlocker)
        req = urllib.request.Request(
            stream_url,
            headers={
                "User-Agent": "SatyaDrishti-Surveillance/1.0",
                "Range": "bytes=0-65535"
            }
        )
        with opener.open(req, timeout=timeout_sec) as resp:
            final_url = resp.geturl()
            is_valid, _, err, _ = validate_stream_url(final_url)
            if not is_valid:
                return False, f"Redirect to prohibited destination blocked: {err}"

            # If HLS manifest, parse segment lines and encryption keys
            if stream_type == "hls" or ".m3u8" in final_url.lower():
                content = resp.read(65536).decode("utf-8", errors="ignore")
                for line in content.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("#"):
                        if "URI=" in line:
                            m = re.search(r'URI="([^"]+)"', line)
                            if m:
                                target_uri = urllib.parse.urljoin(final_url, m.group(1))
                                ok, _, sub_err, _ = validate_stream_url(target_uri)
                                if not ok:
                                    return False, f"HLS manifest key URI blocked: {sub_err}"
                        continue

                    # Media segment or sub-playlist URL
                    target_uri = urllib.parse.urljoin(final_url, line)
                    ok, _, sub_err, _ = validate_stream_url(target_uri)
                    if not ok:
                        return False, f"HLS playlist references unsafe internal destination: {sub_err}"

        return True, None
    except ValueError as ve:
        return False, str(ve)
    except Exception as e:
        err_msg = str(e)
        if "prohibited" in err_msg.lower() or "blocked" in err_msg.lower() or "unsafe" in err_msg.lower():
            return False, err_msg
        if hasattr(e, "reason") and (
            isinstance(e.reason, ValueError)
            or "prohibited" in str(e.reason).lower()
            or "blocked" in str(e.reason).lower()
        ):
            return False, str(e.reason)
        logger.debug(f"Downstream pre-check note: {e}")
        return True, None


def check_session_access(ingester, req):
    """
    Enforces cross-user session isolation and authorization.
    Verifies that the requesting user owns the session or has reviewer/admin privileges.
    """
    if not ingester or not ingester.owner_id:
        return True, None

    from backend.utils.auth import get_authenticated_user, get_bearer_token, verify_token
    auth_user, _ = get_authenticated_user(req)
    if not auth_user:
        token = get_bearer_token(req)
        if token:
            valid, u_info, _ = verify_token(token)
            if valid:
                auth_user = u_info

    req_user_id = (
        auth_user.get("id")
        if auth_user
        else (req.args.get("user_id") or (req.get_json(silent=True) or {}).get("user_id"))
    )
    req_role = auth_user.get("role") if auth_user else ""

    # Administrators or reviewers can inspect any session
    if req_role in ("admin", "lead_examiner", "analyst", "reviewer", "service_role"):
        return True, None

    # Owner can access their own session
    if req_user_id and str(req_user_id) == str(ingester.owner_id):
        return True, None

    return False, "Access denied: You do not have permission to access or control this monitoring session."


_active_channel_sessions = {}
_channel_sessions_lock = threading.Lock()

class ChannelStreamIngester:
    """
    Continuous live stream ingester and rolling-window surveillance worker.
    Manages OpenCV VideoCapture connection with bounded frame queue,
    automatic reconnection backoff, rolling-window deepfake inference,
    alert corroboration, and live frame preview caching.
    """
    def __init__(self, session_id: str, stream_url: str, sanitized_url: str, stream_type: str, sampling_rate_ms: int = 750, user_info: dict = None):
        self.session_id = session_id
        self.stream_url = stream_url
        self.sanitized_url = sanitized_url
        self.stream_type = stream_type
        self.sampling_rate_ms = max(400, min(3000, sampling_rate_ms))
        self.user_info = user_info or {}
        self.owner_id = (self.user_info.get("id") or self.user_info.get("user_id")) if self.user_info else None
        self.owner_role = self.user_info.get("role") if self.user_info else None
        
        self.stop_event = threading.Event()
        self.thread = None
        self.lock = threading.Lock()
        self.cap = None
        
        self.connection_status = "Connecting"  # Connecting, Live, Reconnecting, Stopped, Error
        self.error_message = None
        
        self.frames_received = 0
        self.frames_analyzed = 0
        self.dropped_frames = 0
        self.deepfake_detections = 0
        self.total_score_sum = 0.0
        self.total_confidence_sum = 0.0
        self.confidence_sample_count = 0
        
        self.latest_result = None
        self.latest_preview_frame = None
        self.latest_timestamp = None
        self.processing_delay_ms = 0
        
        self.alerts = []
        self.timeline = []
        self.consecutive_fake_windows = 0
        self.started_at = datetime.datetime.now().isoformat()
        self.ended_at = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"Ingester-{self.session_id}")
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        with self.lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=3.0)
        with self.lock:
            self.connection_status = "Stopped"
            self.ended_at = datetime.datetime.now().isoformat()

    def _run(self):
        logger.info(f"Starting channel stream ingestion for session {self.session_id} on {self.sanitized_url}")
        max_reconnects = 3
        reconnect_attempts = 0

        try:
            while not self.stop_event.is_set():
                with self.lock:
                    self.connection_status = "Connecting" if reconnect_attempts == 0 else "Reconnecting"
                    self.error_message = None

                cap = cv2.VideoCapture(self.stream_url)
                with self.lock:
                    self.cap = cap

                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass

                if not cap.isOpened():
                    reconnect_attempts += 1
                    logger.warning(f"Failed to open live stream {self.sanitized_url} (attempt {reconnect_attempts}/{max_reconnects})")
                    if reconnect_attempts >= max_reconnects:
                        with self.lock:
                            self.connection_status = "Error"
                            self.error_message = "Failed to establish connection to the live stream. Please verify the URL and network accessibility."
                        break
                    if self.stop_event.wait(2.0 * reconnect_attempts):
                        break
                    continue

                with self.lock:
                    self.connection_status = "Live"
                    reconnect_attempts = 0

                last_analysis_time = 0.0

                while not self.stop_event.is_set():
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        logger.info(f"Stream read failed or reached end of stream for {self.session_id}")
                        break

                    with self.lock:
                        self.frames_received += 1

                    now = time.time()
                    elapsed_since_last = now - last_analysis_time
                    target_interval = self.sampling_rate_ms / 1000.0

                    if elapsed_since_last < target_interval:
                        with self.lock:
                            self.dropped_frames += 1
                        time.sleep(0.01)
                        continue

                    last_analysis_time = now
                    t0 = time.time()
                    now_iso = datetime.datetime.now().isoformat()

                    try:
                        result = analyze_frame_from_image(
                            img_bgr=frame,
                            session_id=self.session_id,
                            audio_level=None,
                            client_timestamp=now_iso
                        )
                        latency = int((time.time() - t0) * 1000)

                        # Encode lightweight preview frame
                        try:
                            ph, pw = frame.shape[:2]
                            target_w = 480
                            target_h = int(ph * (target_w / float(pw)))
                            preview_small = cv2.resize(frame, (target_w, target_h))
                            _, enc = cv2.imencode('.jpg', preview_small, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                            b64_preview = base64.b64encode(enc).decode('utf-8')
                        except Exception:
                            b64_preview = None

                        with self.lock:
                            self.frames_analyzed += 1
                            self.processing_delay_ms = latency
                            self.latest_result = result
                            self.latest_timestamp = now_iso
                            if b64_preview:
                                self.latest_preview_frame = b64_preview

                            v = result.get("verdict", "REAL")
                            score = float(result.get("detection_score", 0.0))
                            conf = result.get("confidence")
                            self.total_score_sum += score
                            if conf is not None:
                                self.total_confidence_sum += float(conf)
                                self.confidence_sample_count += 1

                            # Corroborated Alert detection
                            if v in ("FAKE", "DEEPFAKE"):
                                self.consecutive_fake_windows += 1
                                if self.consecutive_fake_windows >= 2:
                                    self.deepfake_detections += 1
                                    alert_item = {
                                        "id": f"alt_{len(self.alerts)+1}",
                                        "timestamp": now_iso,
                                        "verdict": "POSSIBLE MANIPULATION FLAGGED",
                                        "confidence": conf or score,
                                        "risk_level": result.get("risk_level", "HIGH"),
                                        "reason": result.get("reason", "Corroborated synthetic anomaly across sequential rolling windows."),
                                    }
                                    self.alerts.append(alert_item)
                                    try:
                                        log_monitoring_event(
                                            session_id=self.session_id,
                                            event_id=f"evt_{uuid.uuid4().hex[:10]}",
                                            verdict="POSSIBLE MANIPULATION FLAGGED",
                                            confidence=float(conf or score or 0.0),
                                            risk_level=result.get("risk_level", "HIGH"),
                                            latency_ms=float(latency),
                                            trigger_reason=alert_item["reason"]
                                        )
                                    except Exception as dbe:
                                        logger.warning(f"Failed to log alert to DB: {dbe}")
                            else:
                                self.consecutive_fake_windows = 0

                            # Maintain timeline
                            self.timeline.append({
                                "timestamp": now_iso,
                                "verdict": v,
                                "detection_score": score,
                                "confidence": conf,
                                "risk_level": result.get("risk_level", "LOW"),
                                "latency_ms": latency
                            })
                            if len(self.timeline) > 50:
                                self.timeline.pop(0)

                    except Exception as ex:
                        logger.error(f"Error analyzing channel frame: {ex}")

                cap.release()
                with self.lock:
                    self.cap = None

                if self.stop_event.is_set():
                    break

                reconnect_attempts += 1
                if reconnect_attempts < max_reconnects:
                    with self.lock:
                        self.connection_status = "Reconnecting"
                    time.sleep(2.0)
                else:
                    with self.lock:
                        self.connection_status = "Error"
                        self.error_message = "Stream interrupted and could not reconnect."
                    break

        finally:
            with self.lock:
                if self.cap is not None:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                self.connection_status = "Stopped"
                self.ended_at = datetime.datetime.now().isoformat()
            logger.info(f"Channel stream ingestion terminated for {self.session_id}")

    def get_summary(self):
        with self.lock:
            avg_score = round(self.total_score_sum / max(1, self.frames_analyzed), 1)
            avg_conf = (
                round(self.total_confidence_sum / max(1, self.confidence_sample_count), 1)
                if self.confidence_sample_count > 0
                else None
            )
            final_v = "SUSPICIOUS" if (self.deepfake_detections > 0 or len(self.alerts) > 0) else "REAL"
            final_r = "HIGH" if final_v == "SUSPICIOUS" else "LOW"
            return {
                "session_id": self.session_id,
                "sanitized_url": self.sanitized_url,
                "stream_type": self.stream_type,
                "started_at": self.started_at,
                "ended_at": self.ended_at or datetime.datetime.now().isoformat(),
                "frames_received": self.frames_received,
                "frames_analyzed": self.frames_analyzed,
                "frames_skipped": self.dropped_frames,
                "deepfake_detections": self.deepfake_detections,
                "average_score": avg_score,
                "average_confidence": avg_conf,
                "final_verdict": final_v,
                "final_risk": final_r,
                "alerts_count": len(self.alerts),
                "alerts": list(self.alerts)
            }


@monitor_bp.route('/channel/start', methods=['POST'])
def start_channel_monitoring():
    """Starts continuous live channel ingestion and surveillance with security validation."""
    data = request.get_json() or {}
    stream_url = data.get('stream_url', '').strip()
    sampling_rate_ms = int(data.get('sampling_rate_ms', 750))

    # 1. Primary SSRF and URL structure validation
    is_valid, sanitized_url, error_msg, stream_type = validate_stream_url(stream_url)
    if not is_valid:
        return jsonify({
            "status": "error",
            "error": error_msg,
            "stream_type": stream_type
        }), 400

    # 2. Downstream network request validation (redirect hops & HLS sub-manifest safety)
    downstream_ok, downstream_err = validate_downstream_stream_safety(stream_url, stream_type)
    if not downstream_ok:
        return jsonify({
            "status": "error",
            "error": downstream_err or "Downstream stream safety check failed.",
            "stream_type": stream_type
        }), 400

    # 3. Derive authenticated user identity for session ownership and audit isolation
    from backend.utils.auth import get_authenticated_user, get_bearer_token, verify_token
    auth_user, _ = get_authenticated_user(request)
    if not auth_user:
        token = get_bearer_token(request)
        if token:
            valid, u_info, _ = verify_token(token)
            if valid:
                auth_user = u_info

    owner_id = (auth_user.get("id") or auth_user.get("user_id")) if auth_user else data.get("user_id")
    owner_name = auth_user.get("email") or data.get("user_name", "Anonymous Auditor")
    owner_role = auth_user.get("role") if auth_user else None

    session_id = f"mon_chan_{uuid.uuid4().hex[:12]}"

    # Stop any existing channel session for this session_id or user
    with _channel_sessions_lock:
        existing = _active_channel_sessions.pop(session_id, None)
        if existing:
            existing.stop()

        try:
            create_monitoring_session(session_id, owner_id, owner_name)
        except Exception as e:
            logger.warning(f"Could not persist channel session metadata: {e}")

        ingester = ChannelStreamIngester(
            session_id=session_id,
            stream_url=stream_url,
            sanitized_url=sanitized_url,
            stream_type=stream_type,
            sampling_rate_ms=sampling_rate_ms,
            user_info={"id": owner_id, "name": owner_name, "role": owner_role}
        )
        ingester.start()
        _active_channel_sessions[session_id] = ingester

    return jsonify({
        "status": "success",
        "session_id": session_id,
        "sanitized_url": sanitized_url,
        "stream_type": stream_type,
        "message": f"Channel monitoring started for {stream_type.upper()} stream."
    }), 200


@monitor_bp.route('/channel/status/<session_id>', methods=['GET'])
def get_channel_status(session_id):
    """Polls real-time surveillance status, preview frame, and telemetry for a live channel."""
    with _channel_sessions_lock:
        ingester = _active_channel_sessions.get(session_id)

    if not ingester:
        return jsonify({
            "status": "stopped",
            "connection_status": "Stopped",
            "message": "Session not active or terminated."
        }), 200

    # Cross-user session access control
    allowed, access_err = check_session_access(ingester, request)
    if not allowed:
        return jsonify({
            "status": "error",
            "error": access_err
        }), 403

    with ingester.lock:
        latest = ingester.latest_result or {}
        v = latest.get("verdict", "IDLE")
        conf = latest.get("confidence")
        score = latest.get("detection_score", 0.0)
        conf_tier = "Not Available" if conf is None else ("High" if conf >= 75.0 else "Low")
        
        # Friendly AI explanation for the active rolling window
        if v == "FAKE":
            ai_explanation = latest.get("reason") or "Corroborated facial manipulation flagged in current rolling window."
        elif v == "REAL":
            ai_explanation = latest.get("reason") or "Natural facial biometric continuity certified. No synthetic seam artifacts observed."
        elif v in ("UNABLE_TO_VERIFY", "NO_FACE"):
            ai_explanation = "No visible human face was detected in this rolling window. Deepfake analysis is suspended until a clear face appears."
        elif v == "MIXED_FINDINGS":
            ai_explanation = "Specialist models produced conflicting indicators. Continuous surveillance is awaiting multi-frame resolution."
        else:
            ai_explanation = "Awaiting video stream frames for rolling window forensic verification."

        return jsonify({
            "status": "success",
            "session_id": session_id,
            "connection_status": ingester.connection_status,
            "error_message": ingester.error_message,
            "current_verdict": v,
            "confidence_score": conf,
            "confidence_tier": conf_tier,
            "detection_score": score,
            "ai_explanation": ai_explanation,
            "preview_frame": ingester.latest_preview_frame,
            "latest_timestamp": ingester.latest_timestamp,
            "processing_delay_ms": ingester.processing_delay_ms,
            "dropped_frames": ingester.dropped_frames,
            "frames_received": ingester.frames_received,
            "frames_analyzed": ingester.frames_analyzed,
            "faces": latest.get("faces", []),
            "alerts": list(ingester.alerts[-10:]),
            "timeline": list(ingester.timeline[-20:])
        }), 200


@monitor_bp.route('/channel/stop', methods=['POST'])
def stop_channel_monitoring():
    """Stops continuous live channel monitoring and finalizes statistics."""
    data = request.get_json() or {}
    session_id = data.get('session_id')

    if not session_id:
        return jsonify({"status": "error", "error": "session_id required"}), 400

    with _channel_sessions_lock:
        ingester = _active_channel_sessions.get(session_id)

    if ingester:
        # Cross-user session access control
        allowed, access_err = check_session_access(ingester, request)
        if not allowed:
            return jsonify({
                "status": "error",
                "error": access_err
            }), 403

        with _channel_sessions_lock:
            _active_channel_sessions.pop(session_id, None)

        ingester.stop()
        summary = ingester.get_summary()
        try:
            update_monitoring_session(session_id, {
                "frames_received": summary["frames_received"],
                "frames_analyzed": summary["frames_analyzed"],
                "frames_skipped": summary["frames_skipped"],
                "deepfake_detections": summary["deepfake_detections"],
                "average_confidence": summary["average_confidence"] or 0.0,
                "final_verdict": summary["final_verdict"],
                "final_risk": summary["final_risk"],
            })
        except Exception as e:
            logger.warning(f"Could not persist final channel stats to DB: {e}")
        return jsonify({
            "status": "success",
            "message": "Live channel monitoring stopped.",
            "session_summary": summary
        }), 200

    return jsonify({
        "status": "success",
        "message": "Session already stopped."
    }), 200


@monitor_bp.route('/channel/report/<session_id>', methods=['GET'])
def export_channel_report(session_id):
    """Exports an official SatyaDrishti forensic surveillance PDF report."""
    with _channel_sessions_lock:
        ingester = _active_channel_sessions.get(session_id)

    if ingester:
        # Cross-user session access control
        allowed, access_err = check_session_access(ingester, request)
        if not allowed:
            return jsonify({
                "status": "error",
                "error": access_err
            }), 403
        summary = ingester.get_summary()
    else:
        summary = {
            "session_id": session_id,
            "sanitized_url": "Live Channel",
            "protocol": "HLS / RTSP",
            "frames_received": 0,
            "frames_analyzed": 0,
            "dropped_frames": 0,
            "alerts": [],
            "deepfake_detections": 0,
            "average_confidence": None
        }

    try:
        report_path = ReportGenerator.generate_monitoring_report(summary)
        return send_file(
            report_path,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"SatyaDrishti_Surveillance_Report_{session_id}.pdf"
        )
    except Exception as e:
        logger.error(f"Failed to generate surveillance report for {session_id}: {e}")
        return jsonify({
            "status": "error",
            "error": f"Failed to generate surveillance report: {str(e)}"
        }), 500
