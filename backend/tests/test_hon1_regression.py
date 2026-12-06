import os
import unittest
import cv2
import numpy as np

from backend.agents.image_agent import ImageAgent
from backend.agents.fusion_agent import FusionAgent
from backend.forensics.forensic_analyzers import ForensicEvidenceSuite
from backend.preprocessing.face_detector import FaceDetector
from backend.core.decision_system import DecisionState


class TestHON1Regression(unittest.TestCase):
    """
    Regression test suite verifying the fix for false positive on genuine image HON1.jpg.
    Ensures that:
    1. Multi-scale ViT facial crop avoids tight-crop truncation artifacts.
    2. Bilateral eye symmetry corneal reflections use mirrored coordinates and don't fire false anomalies.
    3. Grad-CAM visual explanation is labeled INFORMATIVE, not SUPPORTS_FAKE.
    4. Single-provider external AI vision cannot unilaterally convict a genuine photo with clean forensics.
    5. No manufactured 85% confidence or 'Multi-Provider Consensus' is reported when only 1 provider runs.
    """

    @classmethod
    def setUpClass(cls):
        cls.image_agent = ImageAgent()
        cls.fusion_agent = FusionAgent()
        cls.forensics = ForensicEvidenceSuite()
        cls.face_detector = FaceDetector()

        # Locate HON1.jpg with absolute paths
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        candidates = [
            os.path.join(base_dir, "scratch", "image_eval_set", "inwild_HON1.jpg"),
            os.path.join(base_dir, "backend", "uploads", "b498be53-f941-4d5d-811f-167fbd4cbe3f_HON1.jpg"),
            os.path.join(base_dir, "scratch", "image_eval_set", "inwild_profile.jpeg"),
        ]
        cls.hon1_path = next((p for p in candidates if os.path.exists(p)), None)

    def setUp(self):
        if not self.hon1_path:
            self.skipTest("HON1.jpg test sample not found in workspace.")

    def test_01_hon1_face_detection_and_glint_symmetry(self):
        """Verify corneal reflection glint analysis does not fire false asymmetry on HON1."""
        img = cv2.imread(self.hon1_path)
        self.assertIsNotNone(img, "Failed to load HON1.jpg image")

        faces = self.face_detector.detect_faces(img)
        self.assertGreater(len(faces), 0, "No face detected in HON1.jpg")

        face_bbox = faces[0]
        forensic_res = self.forensics.evaluate(img, face_bbox=face_bbox)

        # Verify eye analysis does not fire an anomaly
        facial_data = forensic_res.get("facial_regions", {})
        regional_metrics = facial_data.get("regional_metrics", {})
        eye_metrics = regional_metrics.get("eyes", {})

        glint_disp = eye_metrics.get("glint_disparity")
        if glint_disp is not None:
            self.assertLess(
                glint_disp,
                0.20,
                f"Corneal reflection glint disparity is falsely elevated: {glint_disp} (expected < 0.20)"
            )

        # Check evidence cards
        cards = self.forensics.generate_evidence_cards(
            forensic_res, img, face_bbox=face_bbox, verdict=DecisionState.REAL
        )
        eye_card = next((c for c in cards if c.get("id") == "eyes"), None)
        if eye_card:
            self.assertNotEqual(
                eye_card.get("verdict_support"),
                "SUPPORTS_FAKE",
                f"Eye symmetry evidence card falsely supports FAKE: {eye_card}"
            )

    def test_02_hon1_gradcam_is_informative_not_supports_fake(self):
        """Verify model spatial attention Grad-CAM is marked INFORMATIVE, not SUPPORTS_FAKE."""
        img = cv2.imread(self.hon1_path)
        faces = self.face_detector.detect_faces(img)
        forensic_res = self.forensics.evaluate(img, face_bbox=faces[0])

        cards = self.forensics.generate_evidence_cards(
            forensic_res, img, face_bbox=faces[0], verdict=DecisionState.FAKE
        )
        gradcam_card = next((c for c in cards if c.get("id") == "model_attention_gradcam"), None)
        if gradcam_card:
            self.assertEqual(
                gradcam_card.get("verdict_support"),
                "INFORMATIVE",
                f"Grad-CAM must be INFORMATIVE, got: {gradcam_card.get('verdict_support')}"
            )

    def test_03_hon1_vit_multiscale_avoids_false_positive(self):
        """Verify ViT multi-scale perspective correctly discounts eyebrow/forehead truncation."""
        res = self.image_agent.analyze(self.hon1_path, selected_providers=[])

        # Check model scores
        models = {m["name"]: m for m in res.get("models", [])}
        if "Vision Transformer (ViT-B/16)" in models and models["Vision Transformer (ViT-B/16)"]["raw_score"] is not None:
            vit_score = models["Vision Transformer (ViT-B/16)"]["raw_score"]
            # ViT should not score > 0.50 (prior false positive was 0.9849)
            self.assertLess(
                vit_score,
                0.50,
                f"ViT falsely predicted FAKE on genuine HON1.jpg: score={vit_score}"
            )

        # Primary prediction must NOT be decisive FAKE
        self.assertNotEqual(
            res.get("prediction"),
            DecisionState.FAKE,
            f"HON1.jpg was classified as FAKE by ImageAgent: {res.get('prediction')}"
        )

    def test_04_fusion_single_provider_gemini_fake_no_false_consensus(self):
        """Verify that single-provider Gemini FAKE cannot force multi-provider consensus or decisive FAKE."""
        # Run primary analysis
        primary_res = self.image_agent.analyze(self.hon1_path, selected_providers=[])

        # Simulate Gemini FAKE output matching the exact reported failure case
        simulated_visual = {
            "provider": "multi_provider_vision",
            "active_providers": ["gemini"],
            "providers_attempted": ["gemini"],
            "providers_succeeded": ["gemini"],
            "providers_failed": [],
            "consensus_assessment": "FAKE",
            "consensus_reason": "Google Gemini indicates synthetic manipulation (single active provider; 1/1).",
            "visual_synthetic_score": 0.85,
            "observable_anomalies": [
                "unnatural digital smoothing",
                "irregular reflections"
            ],
            "external_ai_configured": True
        }

        primary_with_gemini = dict(primary_res)
        primary_with_gemini["visual_analysis"] = simulated_visual

        fused = self.fusion_agent.fuse("ImageAgent", agent_output=primary_with_gemini)

        # 1. Verdict must be REAL (cannot be convicted as FAKE nor stalled as UNCERTAIN)
        self.assertIn(
            fused.get("canonical_verdict"),
            (DecisionState.REAL, "REAL"),
            f"HON1.jpg was not classified as REAL under single-provider vision disagreement: {fused}"
        )
        self.assertNotEqual(
            fused.get("original_verdict"),
            DecisionState.FAKE,
            f"HON1.jpg was convicted as FAKE under single-provider vision disagreement: {fused}"
        )

        # 2. Reason must NOT falsely claim Multi-Provider Consensus when only 1 provider ran
        self.assertNotIn(
            "multi-provider consensus",
            fused.get("reason", "").lower(),
            f"Reason falsely claimed multi-provider consensus with only 1 provider: {fused.get('reason')}"
        )

        # 3. Single uncorroborated vision provider must not unilaterally trigger evidence conflict
        self.assertFalse(
            fused.get("disagreement_detected"),
            "Disagreement was falsely triggered by a single external vision provider on authentic portrait."
        )

    def test_05_picture_jpeg_high_vit_authentic_consensus(self):
        """
        Verify that picture.jpeg (with elevated ViT=0.9959, authentic Xception=0.4294,
        authentic ResNet=0.0642, and clean physical forensics) is correctly classified as REAL,
        avoiding recurring INCONCLUSIVE / UNCERTAIN deadlocks.
        """
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        picture_path = os.path.join(base_dir, "scratch", "image_eval_set", "inwild_picture.jpeg")
        if not os.path.exists(picture_path):
            self.skipTest("inwild_picture.jpeg not found.")

        res = self.image_agent.analyze(picture_path, selected_providers=[])
        self.assertIn(
            res.get("canonical_verdict"),
            (DecisionState.REAL, "REAL"),
            f"picture.jpeg must be classified as REAL, got: {res.get('canonical_verdict')}"
        )
        self.assertFalse(
            res.get("disagreement_detected"),
            "Disagreement was falsely triggered on picture.jpeg despite authentic consensus."
        )
        fake_p = res.get("fake_probability")
        self.assertIsNotNone(fake_p)
        self.assertLessEqual(
            fake_p,
            0.44,
            f"Calibrated fake probability for picture.jpeg must be <= 0.44, got {fake_p}"
        )

    def test_06_professional_jpeg_high_vit_sensor_noise_no_false_negative(self):
        """
        Verify that manipulated portrait inwild_professional.jpeg (with elevated ViT=0.9832
        and physical sensor noise anomaly) is NOT suppressed into a false negative (REAL).
        Must remain UNCERTAIN / abstention.
        """
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        prof_path = os.path.join(base_dir, "scratch", "image_eval_set", "inwild_professional.jpeg")
        if not os.path.exists(prof_path):
            self.skipTest("inwild_professional.jpeg not found.")

        res = self.image_agent.analyze(prof_path, selected_providers=[])
        self.assertNotEqual(
            res.get("canonical_verdict"),
            DecisionState.REAL,
            f"Manipulated inwild_professional.jpeg must NOT become a false negative (REAL): {res}"
        )
        self.assertEqual(
            res.get("canonical_verdict"),
            DecisionState.FAKE,
            f"Manipulated inwild_professional.jpeg with sensor noise must resolve as FAKE, got: {res.get('canonical_verdict')}"
        )
        self.assertTrue(res.get("is_binary_fallback"))


if __name__ == "__main__":
    unittest.main()
