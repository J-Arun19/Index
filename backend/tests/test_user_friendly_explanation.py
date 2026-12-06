import os
import unittest
from backend.agents.explanation_agent import generate_user_friendly_explanation, ExplanationAgent
from backend.core.nlp_response import generate_nlp_response
from backend.utils.report_generator import ReportGenerator


class TestUserFriendlyExplanation(unittest.TestCase):
    """
    Validates that forensic explanations:
    1. Are crystal-clear, plain English without developer jargon in Level 1.
    2. Prohibit terms: ResNet18, XceptionNet, ViT, PRNU, ELA, FFT, Temperature Scaling, Fused Probability, Decision Margin, UNCERTAIN.
    3. Maintain single source of truth across REAL, FAKE, and NOT_SUITABLE verdicts.
    """

    def setUp(self):
        self.prohibited_jargon = [
            "resnet",
            "xception",
            "vision transformer",
            "vit-b",
            "prnu",
            "error level analysis",
            "fft",
            "fast fourier",
            "temperature scaling",
            "fused probability",
            "decision margin",
            "uncertain under the system",
            "abstained",
        ]

    def _assert_no_jargon(self, text: str):
        if not text:
            return
        t_low = text.lower()
        for term in self.prohibited_jargon:
            self.assertNotIn(term, t_low, f"Prohibited jargon '{term}' found in user-facing explanation: {text}")

    def test_1_high_confidence_real(self):
        ufe = generate_user_friendly_explanation(
            verdict="REAL",
            confidence=92.5,
            confidence_level="High",
            fake_probability=0.075,
            evidence_cards=[
                {"id": "face_boundary", "label": "SUPPORTS REAL", "title": "Face Boundary & Jawline Transition"},
                {"id": "sensor_noise", "label": "SUPPORTS REAL", "title": "Sensor Noise Residuals"},
                {"id": "skin_texture", "label": "SUPPORTS REAL", "title": "Skin Texture & Pores"},
            ],
            media_type="image",
        )
        self.assertEqual(ufe["verdict"], "REAL")
        self.assertEqual(ufe["confidence_tier"], "High")
        self.assertGreaterEqual(ufe["confidence_percentage"], 90.0)
        self.assertIsNone(ufe["why_confidence_is_limited"])
        self._assert_no_jargon(ufe["what_does_this_mean"])
        self._assert_no_jargon(ufe["what_should_user_do"])
        self.assertIn("authentic", ufe["what_does_this_mean"].lower())

    def test_2_low_confidence_real(self):
        ufe = generate_user_friendly_explanation(
            verdict="REAL",
            confidence=52.0,
            confidence_level="Low",
            fake_probability=0.48,
            is_binary_fallback=True,
            disagreement_detected=True,
            media_type="image",
        )
        self.assertEqual(ufe["verdict"], "REAL")
        self.assertEqual(ufe["confidence_tier"], "Low")
        self.assertIsNotNone(ufe["why_confidence_is_limited"])
        self._assert_no_jargon(ufe["why_confidence_is_limited"])
        self._assert_no_jargon(ufe["what_does_this_mean"])
        self.assertIn("conflicting", ufe["why_confidence_is_limited"].lower())

    def test_3_high_confidence_fake(self):
        ufe = generate_user_friendly_explanation(
            verdict="FAKE",
            confidence=96.0,
            confidence_level="High",
            fake_probability=0.96,
            evidence_cards=[
                {"id": "ela_compression", "label": "SUPPORTS FAKE", "title": "Compression Discrepancy"},
                {"id": "sensor_noise", "label": "SUPPORTS FAKE", "title": "Sensor Noise Residuals"},
                {"id": "eye_symmetry", "label": "SUPPORTS FAKE", "title": "Ocular Geometry & Reflections"},
            ],
            media_type="image",
        )
        self.assertEqual(ufe["verdict"], "FAKE")
        self.assertEqual(ufe["confidence_tier"], "High")
        self.assertIsNone(ufe["why_confidence_is_limited"])
        self._assert_no_jargon(ufe["what_does_this_mean"])
        self._assert_no_jargon(ufe["what_should_user_do"])
        self.assertIn("skepticism", ufe["what_should_user_do"].lower())

    def test_4_low_confidence_fake(self):
        ufe = generate_user_friendly_explanation(
            verdict="FAKE",
            confidence=54.0,
            confidence_level="Low",
            fake_probability=0.54,
            is_binary_fallback=True,
            media_type="image",
        )
        self.assertEqual(ufe["verdict"], "FAKE")
        self.assertEqual(ufe["confidence_tier"], "Low")
        self.assertIsNotNone(ufe["why_confidence_is_limited"])
        self._assert_no_jargon(ufe["why_confidence_is_limited"])
        self._assert_no_jargon(ufe["what_should_user_do"])
        self.assertIn("caution", ufe["what_should_user_do"].lower())

    def test_5_conflicting_specialist_models(self):
        ufe = generate_user_friendly_explanation(
            verdict="FAKE",
            confidence=51.0,
            confidence_level="Low",
            fake_probability=0.51,
            models=[
                {"name": "XceptionNet", "predicted_class": "REAL", "raw_score": 0.12},
                {"name": "Vision Transformer", "predicted_class": "FAKE", "raw_score": 0.94},
            ],
            is_binary_fallback=True,
            disagreement_detected=True,
            media_type="image",
        )
        self.assertEqual(ufe["verdict"], "FAKE")
        self.assertEqual(ufe["confidence_tier"], "Low")
        self.assertTrue(ufe["is_conflicted"])
        self.assertIsNotNone(ufe["why_confidence_is_limited"])
        self._assert_no_jargon(ufe["why_confidence_is_limited"])

    def test_6_unsupported_media_non_face(self):
        ufe = generate_user_friendly_explanation(
            verdict="NOT_SUITABLE",
            media_type="image",
        )
        self.assertEqual(ufe["verdict"], "NOT_SUITABLE")
        self.assertEqual(ufe["confidence_tier"], "Not Performed")
        self.assertIsNone(ufe["confidence_percentage"])
        self.assertIn("human face", ufe["what_should_user_do"].lower())
        self._assert_no_jargon(ufe["what_does_this_mean"])

    def test_7_conversational_inquiry_plain_language(self):
        mock_analysis = {
            "verdict": "FAKE",
            "fake_probability": 0.89,
            "confidence": 89.0,
            "confidence_level": "High",
            "user_friendly_explanation": generate_user_friendly_explanation(
                verdict="FAKE",
                confidence=89.0,
                confidence_level="High",
                fake_probability=0.89,
                evidence_cards=[
                    {"id": "ela_compression", "label": "SUPPORTS FAKE", "title": "Compression Discrepancy"},
                ],
                media_type="image",
            ),
        }

        # Query 1: Is this real or fake?
        res1 = generate_nlp_response(mock_analysis, "Is this a deepfake?")
        self.assertIn("FAKE", res1["answer"])
        self.assertNotIn("UNCERTAIN", res1["answer"])
        self._assert_no_jargon(res1["answer"])

        # Query 2: What should I do?
        res2 = generate_nlp_response(mock_analysis, "What should I do?")
        self._assert_no_jargon(res2["answer"])
        self.assertIn("verification", res2["answer"].lower())

        # Query 3: What did you find?
        res3 = generate_nlp_response(mock_analysis, "What did you find?")
        self._assert_no_jargon(res3["answer"])
        self.assertIn("Findings", res3["answer"])

    def test_8_pdf_report_generation(self):
        output_pdf = "backend/uploads/test_plain_english_report.pdf"
        os.makedirs("backend/uploads", exist_ok=True)
        report_data = {
            "verdict": "FAKE",
            "fake_probability": 0.88,
            "confidence": 88.0,
            "confidence_level": "High",
            "user_friendly_explanation": generate_user_friendly_explanation(
                verdict="FAKE",
                confidence=88.0,
                confidence_level="High",
                fake_probability=0.88,
                evidence_cards=[
                    {"id": "ela_compression", "label": "SUPPORTS FAKE", "title": "Compression Discrepancy"},
                    {"id": "sensor_noise", "label": "SUPPORTS FAKE", "title": "Sensor Noise Residuals"},
                ],
                media_type="image",
            ),
            "features": {"blur_score": 75.0},
            "quality_gate": {"blur_score": 75.0, "face_detected": True, "resolution": [512, 512]},
        }
        context = {
            "analysis_id": "test_pe_001",
            "media_type": "image",
            "uploaded_file": "sample.png",
            "report_path": output_pdf,
            "fusion_result": report_data,
            "image_agent_result": report_data,
            "confidence_result": {"confidence": 88.0, "level": "High"},
            "explanation": report_data["user_friendly_explanation"],
        }
        pdf_path = ReportGenerator.generate_report(context)
        self.assertTrue(os.path.exists(pdf_path))
        self.assertGreater(os.path.getsize(pdf_path), 1000)


if __name__ == "__main__":
    unittest.main()
