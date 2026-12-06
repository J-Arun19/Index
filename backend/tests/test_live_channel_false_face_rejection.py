import os
import sys
import unittest
import numpy as np
import cv2
import time
from flask import Flask

from backend.preprocessing.face_detector import FaceDetector
from backend.api.monitor import (
    monitor_bp,
    validate_candidate_face_crop,
    check_scene_transition,
    get_or_update_track,
    analyze_frame_from_image,
    _session_face_tracks,
    _session_last_frames,
)

def create_test_app():
    app = Flask(__name__)
    app.config["TESTING"] = True
    app.register_blueprint(monitor_bp, url_prefix="/api/monitor")
    return app

class TestFalseFaceDetectionRejection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_test_app()
        cls.client = cls.app.test_client()
        cls.detector = FaceDetector()

    def setUp(self):
        _session_face_tracks.clear()
        _session_last_frames.clear()

    def tearDown(self):
        _session_face_tracks.clear()
        _session_last_frames.clear()

    # =========================================================================
    # 1. Non-Face Object Rejection (Anatomical Charts, Graphics, Banners)
    # =========================================================================
    def test_flat_diagram_rejection_by_texture_and_cel_shading(self):
        """Flat graphics, cel-shaded illustrations, or uniform color patches must fail candidate validation."""
        frame = np.full((480, 640, 3), 40, dtype=np.uint8)
        
        # 1. Solid color box (like a graphic banner or slide background)
        solid_crop = np.full((120, 120, 3), 180, dtype=np.uint8)
        valid, reason = validate_candidate_face_crop(frame, (100, 100, 120, 120), solid_crop)
        self.assertFalse(valid, "Solid color patch should be rejected")
        self.assertTrue("flat" in reason.lower() or "texture" in reason.lower())

        # 2. Cel-shaded / flat medical diagram block (few discrete colors, flat ratio > 50%)
        diagram_crop = np.zeros((150, 150, 3), dtype=np.uint8)
        diagram_crop[:75, :] = [180, 160, 220] # Flesh tone block
        diagram_crop[75:, :] = [20, 20, 200]   # Red anatomical diagram section
        valid, reason = validate_candidate_face_crop(frame, (200, 200, 150, 150), diagram_crop)
        self.assertFalse(valid, "Cel-shaded/flat graphic region should be rejected")

    def test_non_skin_graphic_and_extreme_aspect_ratio_rejection(self):
        """Text banners, tickers, or non-skin elements must be rejected."""
        frame = np.full((480, 640, 3), 30, dtype=np.uint8)

        # 1. News ticker (extreme aspect ratio w/h = 4.0)
        ticker_crop = np.random.randint(50, 200, (50, 200, 3), dtype=np.uint8)
        valid, reason = validate_candidate_face_crop(frame, (10, 400, 200, 50), ticker_crop)
        self.assertFalse(valid, "Wide aspect ratio (ticker) should be rejected")
        self.assertIn("aspect ratio", reason.lower())

        # 2. Textured blue graphic / slide box with no human skin tone
        blue_crop = np.zeros((100, 100, 3), dtype=np.uint8)
        blue_crop[:, :, 0] = np.random.randint(180, 255, (100, 100), dtype=np.uint8) # Blue
        blue_crop[:, :, 1] = np.random.randint(50, 200, (100, 100), dtype=np.uint8)  # Green
        blue_crop[:, :, 2] = np.random.randint(0, 40, (100, 100), dtype=np.uint8)    # Red (no warm tones)
        valid, reason = validate_candidate_face_crop(frame, (50, 50, 100, 100), blue_crop)
        self.assertFalse(valid, "Non-skin color region must be rejected")
        self.assertIn("skin", reason.lower())

    def test_is_valid_face_region_texture_enforcement(self):
        """is_valid_face_region must reject low-texture or uniform regions."""
        flat_img = np.full((100, 100, 3), 128, dtype=np.uint8)
        self.assertFalse(self.detector.is_valid_face_region(flat_img, (10, 10, 80, 80)))

    # =========================================================================
    # 2. Genuine Human Face Verification vs Diagram Frame
    # =========================================================================
    def test_genuine_face_retention_with_synthetic_face(self):
        """A frame with natural face texture, eyes, and mouth should be recognized as a valid candidate."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Create a textured realistic skin crop
        h, w = 140, 140
        face_crop = np.zeros((h, w, 3), dtype=np.uint8)
        # Typical skin tone in BGR: B: 110-140, G: 130-170, R: 180-230
        face_crop[:, :, 0] = np.random.randint(110, 130, (h, w), dtype=np.uint8)
        face_crop[:, :, 1] = np.random.randint(140, 170, (h, w), dtype=np.uint8)
        face_crop[:, :, 2] = np.random.randint(190, 225, (h, w), dtype=np.uint8)
        # Add eyes (darker regions)
        face_crop[40:55, 30:55] = 40
        face_crop[40:55, 85:110] = 40
        # Add mouth
        face_crop[100:115, 50:90] = [60, 60, 150]
        
        valid, reason = validate_candidate_face_crop(frame, (100, 100, w, h), face_crop)
        self.assertTrue(valid, f"Textured human face candidate should be valid: {reason}")

    # =========================================================================
    # 3. Multi-Face Tracking Confirmation & Temporal Stability
    # =========================================================================
    def test_probationary_track_not_confirmed_on_single_unverified_hit(self):
        """Single-frame hits without 2 verified eyes must remain probationary and not confirmed."""
        session_id = "test_track_session_1"
        bbox = (100, 100, 120, 120)
        
        # Frame 1: Single hit, not anatomically confirmed
        track_id, data = get_or_update_track(
            session_id, bbox, 640, 480, 25.0, 25.0, is_anatomically_confirmed=False
        )
        self.assertFalse(data["confirmed"], "First unconfirmed hit should be probationary (confirmed=False)")

        # Frame 2: Second hit on same spatial location -> Confirmed!
        track_id_2, data_2 = get_or_update_track(
            session_id, (102, 101, 118, 122), 640, 480, 25.0, 25.0, is_anatomically_confirmed=False
        )
        self.assertEqual(track_id, track_id_2, "Track ID should persist for matching spatial bbox")
        self.assertTrue(data_2["confirmed"], "Second hit should promote track to confirmed=True")

    def test_anatomically_confirmed_face_promotes_immediately(self):
        """Face with 2 verified eyes and high landmark quality confirms immediately on frame 1."""
        session_id = "test_track_session_2"
        bbox = (150, 150, 130, 130)
        track_id, data = get_or_update_track(
            session_id, bbox, 640, 480, 20.0, 20.0, is_anatomically_confirmed=True
        )
        self.assertTrue(data["confirmed"], "Anatomically verified face should be confirmed immediately")

    def test_unconfirmed_track_pruning(self):
        """Probationary tracks that do not receive subsequent hits must expire quickly."""
        session_id = "test_track_session_3"
        bbox = (50, 50, 80, 80)
        track_id, data = get_or_update_track(
            session_id, bbox, 640, 480, 20.0, 20.0, is_anatomically_confirmed=False
        )
        self.assertFalse(data["confirmed"])

        # Force track timestamp to 1.5 seconds ago (past 1.0s unconfirmed expiration)
        _session_face_tracks[session_id][track_id]["last_seen"] = time.time() - 1.5

        # Seed an active track so session isn't empty when pruning
        _session_face_tracks[session_id]["T99"] = {
            "track_id": "T99",
            "created_at": time.time(),
            "last_seen": time.time(),
            "hits": 3,
            "confirmed": True,
            "last_box": (300, 300, 100, 100)
        }

        # Call get_or_update_track with a distant bbox to trigger stale pruning
        new_track_id, _ = get_or_update_track(
            session_id, (400, 400, 90, 90), 640, 480, 20.0, 20.0, is_anatomically_confirmed=False
        )
        # Check that original unconfirmed track box was pruned
        boxes = [v["last_box"] for v in _session_face_tracks[session_id].values()]
        self.assertNotIn(bbox, boxes, "Expired unconfirmed track should be pruned")

    # =========================================================================
    # 4. Camera Cut / Scene Transition Track Reset
    # =========================================================================
    def test_camera_cut_resets_tracks(self):
        """A sudden major scene transition (camera cut) must purge stale tracks."""
        session_id = "test_scene_session"
        # Seed an active track
        track_id, data = get_or_update_track(
            session_id, (100, 100, 100, 100), 640, 480, 20.0, 20.0, is_anatomically_confirmed=True
        )
        self.assertTrue(data["confirmed"])

        # Initial frame (black frame)
        frame1 = np.zeros((240, 320, 3), dtype=np.uint8)
        cut1 = check_scene_transition(session_id, frame1)
        self.assertFalse(cut1, "Initial frame should not trigger camera cut")

        # Second frame: completely white (major scene difference > 55.0)
        frame2 = np.full((240, 320, 3), 255, dtype=np.uint8)
        cut2 = check_scene_transition(session_id, frame2)
        self.assertTrue(cut2, "Drastic scene change should trigger camera cut")

        # Check that tracks were reset
        self.assertEqual(len(_session_face_tracks.get(session_id, {})), 0, "Tracks must be cleared after camera cut")

    # =========================================================================
    # 5. Full Pipeline: No Human Face / Diagram Frames Return UNABLE_TO_VERIFY
    # =========================================================================
    def test_zero_face_frame_contract(self):
        """When 0 faces are detected or all candidates are rejected, verdict must be UNABLE_TO_VERIFY with None confidence."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Draw some non-face shapes (circles, squares, text)
        cv2.putText(frame, "PRESENTATION SLIDE - MEDICAL RESEARCH", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.rectangle(frame, (100, 150), (300, 350), (0, 0, 200), -1) # Red rectangle diagram

        result = analyze_frame_from_image(frame, session_id="test_no_face_session")
        self.assertEqual(result["verdict"], "UNABLE_TO_VERIFY")
        self.assertIsNone(result["confidence"], "Confidence must be None ('Not Available') when 0 faces detected")
        self.assertEqual(len(result["faces"]), 0, "No false faces should be reported")
        self.assertIn("no detectable human face", result["reason"].lower())

    # =========================================================================
    # 6. Absence of MIXED_FINDINGS as Final Verdict
    # =========================================================================
    def test_no_mixed_findings_verdict(self):
        """Pipeline must never produce MIXED_FINDINGS as the final verdict."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = analyze_frame_from_image(frame, session_id="test_verdict_contract")
        self.assertNotEqual(result.get("verdict"), "MIXED_FINDINGS")
        self.assertIn(result.get("verdict"), ["REAL", "FAKE", "UNABLE_TO_VERIFY"])

if __name__ == "__main__":
    unittest.main()
