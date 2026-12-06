import unittest
import os
import tempfile
from backend.core.decision_system import DecisionState, DecisionResult, SafetyDecisionSystem
from backend.agents.explanation_agent import ExplanationAgent
from backend.agents.fusion_agent import FusionAgent
from backend.agents.image_agent import ImageAgent
from backend.core.nlp_response import generate_nlp_response
from backend.utils.report_generator import ReportGenerator
from backend.preprocessing.quality_gate import QualityGateResult
from backend.core.context import AnalysisContext


class TestVerdictExplanationUIConsistency(unittest.TestCase):
    """
    Validates end-to-end consistency across all result components:
    Primary verdict, explanation, summary, user-facing statement,
    recommendations, conversational NLP, and PDF reports.
    """

    def setUp(self):
        self.explanation_agent = ExplanationAgent()

    def test_01_fake_verdict_explanation_consistency(self):
        """
        When canonical verdict is FAKE, no component may describe the analysis
        as REAL or UNCERTAIN, and stale abstention/manual-verification strings must be absent.
        """
        expl_res = self.explanation_agent.explain(
            verdict=DecisionState.FAKE,
            confidence_level="High",
            media_type="image",
            features={"edge_boundary_artifacts": 0.82, "fft_spectral_anomaly": 0.65},
            evidence=[
                "Facial region analysis identified local forensic anomalies: Discontinuous gradient fall-off",
                "Specialist classifiers measured a calibrated synthetic probability of 84.0%",
            ],
            reason="Strong specialist neural consensus confirms synthetic manipulation.",
            user_facing_statement="Specialist classifiers measured a calibrated synthetic probability of 84.0%, corroborated by neural feature inspection (Xception: 99.0%, ViT: 99.0%).",
            models=[
                {"name": "XceptionNet", "predicted_class": "FAKE", "raw_score": 0.99},
                {"name": "ViT-B/16", "predicted_class": "FAKE", "raw_score": 0.99},
            ],
        )

        # 1. State and explanation
        self.assertEqual(expl_res["verdict"], DecisionState.FAKE)
        self.assertEqual(expl_res["prediction"], DecisionState.FAKE)
        self.assertIn("FAKE", expl_res["explanation"])
        self.assertNotIn("UNCERTAIN", expl_res["explanation"])
        self.assertNotIn("Evaluated as UNCERTAIN", expl_res["explanation"])
        self.assertNotIn("Secondary manual verification is recommended", expl_res["explanation"])

        # 2. Recommendation
        self.assertIn("Deepfake manipulation flagged", expl_res["recommendation"])
        self.assertNotIn("Insufficient evidence", expl_res["recommendation"])

        # 3. Evidence cleanliness
        for ev in expl_res["evidence"]:
            self.assertNotIn("abstained", ev.lower())
            self.assertNotIn("evaluated as uncertain", ev.lower())
            self.assertNotIn("secondary manual verification is recommended", ev.lower())

        # 4. Conversational NLP inquiry consistency
        nlp = generate_nlp_response({
            "verdict": "FAKE",
            "canonical_verdict": "FAKE",
            "primary_verdict": "FAKE",
            "fake_probability": 0.84,
            "confidence": 84.0,
            "confidence_level": "High",
            "reason": "Strong specialist neural consensus confirms synthetic manipulation.",
        })
        self.assertEqual(nlp["canonical_verdict"], "FAKE")
        self.assertIn("classified as FAKE", nlp["answer"])
        self.assertNotIn("UNCERTAIN", nlp["answer"])
        self.assertNotIn("Secondary manual verification is advised", nlp["answer"])

        # 5. PDF Report consistency
        fake_context = {
            "analysis_id": "test_fake_consistency",
            "uploaded_file": "synthetic_portrait.jpg",
            "media_type": "image",
            "fusion_result": {
                "verdict": "FAKE",
                "canonical_verdict": "FAKE",
                "primary_verdict": "FAKE",
                "fake_probability": 0.84,
                "confidence": 84.0,
                "confidence_level": "High",
                "is_binary_fallback": False,
            },
            "explanation": expl_res,
        }
        pdf_path = ReportGenerator.generate_report(fake_context)
        self.assertTrue(os.path.isfile(pdf_path))
        # Ensure file was written and is non-empty
        self.assertGreater(os.path.getsize(pdf_path), 1000)

    def test_02_real_verdict_explanation_consistency(self):
        """
        When canonical verdict is REAL, explanation and recommendations must reflect authenticity,
        with no claims of UNCERTAIN or synthetic manipulation.
        """
        expl_res = self.explanation_agent.explain(
            verdict=DecisionState.REAL,
            confidence_level="High",
            media_type="image",
            features={"edge_boundary_artifacts": 0.08, "fft_spectral_anomaly": 0.12},
            evidence=[
                "Facial region analysis detected no significant manipulation artifacts across neural classifiers (88.0% authentic probability).",
            ],
            reason="Authentic camera photograph features confirmed across neural and forensic analyzers.",
            user_facing_statement="Facial region analysis detected no significant manipulation artifacts across neural classifiers (88.0% authentic probability).",
            models=[
                {"name": "XceptionNet", "predicted_class": "REAL", "raw_score": 0.12},
                {"name": "ViT-B/16", "predicted_class": "REAL", "raw_score": 0.10},
            ],
        )

        self.assertEqual(expl_res["verdict"], DecisionState.REAL)
        self.assertEqual(expl_res["prediction"], DecisionState.REAL)
        self.assertIn("REAL", expl_res["explanation"])
        self.assertNotIn("UNCERTAIN", expl_res["explanation"])
        self.assertNotIn("deepfake manipulation patterns", expl_res["explanation"].lower())
        self.assertIn("No strong evidence of manipulation", expl_res["recommendation"])

        # Conversational NLP
        nlp = generate_nlp_response({
            "verdict": "REAL",
            "canonical_verdict": "REAL",
            "primary_verdict": "REAL",
            "fake_probability": 0.12,
            "confidence": 88.0,
            "confidence_level": "High",
            "reason": "Authentic camera photograph features confirmed.",
        })
        self.assertEqual(nlp["canonical_verdict"], "REAL")
        self.assertIn("classified as REAL", nlp["answer"])
        self.assertNotIn("UNCERTAIN", nlp["answer"])

        # PDF Report
        real_context = {
            "analysis_id": "test_real_consistency",
            "uploaded_file": "genuine_camera_photo.jpg",
            "media_type": "image",
            "fusion_result": {
                "verdict": "REAL",
                "canonical_verdict": "REAL",
                "primary_verdict": "REAL",
                "fake_probability": 0.12,
                "confidence": 88.0,
                "confidence_level": "High",
                "is_binary_fallback": False,
            },
            "explanation": expl_res,
        }
        pdf_path = ReportGenerator.generate_report(real_context)
        self.assertTrue(os.path.isfile(pdf_path))
        self.assertGreater(os.path.getsize(pdf_path), 1000)

    def test_03_provisional_verdict_presentation_consistency(self):
        """
        When evidence is ambiguous or models conflict, system assigns a provisional binary verdict
        with low confidence and manual review recommendations, without presenting UNCERTAIN to the user.
        """
        expl_res = self.explanation_agent.explain(
            verdict=DecisionState.REAL,
            confidence_level="Low",
            media_type="image",
            features={},
            evidence=[],
            reason="Provisional assessment: Evidence is inconclusive across evaluated models.",
            user_facing_statement="Provisional assessment: Evaluated under system decision policy; independent verification is advised.",
        )

        self.assertEqual(expl_res["verdict"], DecisionState.REAL)
        self.assertNotIn("UNCERTAIN", expl_res["explanation"])

        nlp = generate_nlp_response({
            "verdict": "REAL",
            "canonical_verdict": "REAL",
            "primary_verdict": "REAL",
            "fake_probability": 0.49,
            "confidence": 51.0,
            "confidence_level": "Low",
            "reason": "Specialist detectors produced contradictory predictions.",
        })
        self.assertEqual(nlp["canonical_verdict"], "REAL")
        self.assertNotIn("UNCERTAIN", nlp["answer"])

        provisional_context = {
            "analysis_id": "test_provisional_consistency",
            "uploaded_file": "ambiguous_sample.jpg",
            "media_type": "image",
            "fusion_result": {
                "verdict": "REAL",
                "canonical_verdict": "REAL",
                "primary_verdict": "REAL",
                "fake_probability": 0.49,
                "confidence": 51.0,
                "confidence_level": "Low",
                "is_binary_fallback": True,
            },
            "explanation": expl_res,
        }
        pdf_path = ReportGenerator.generate_report(provisional_context)
        self.assertTrue(os.path.isfile(pdf_path))
        self.assertGreater(os.path.getsize(pdf_path), 1000)

    def test_04_strong_specialist_fake_overrides_disagreement_without_stale_uncertain(self):
        """
        When strong specialist neural detectors indicate FAKE while a secondary provider disagrees,
        the decision system and fusion agent must establish canonical FAKE without any stale
        UNCERTAIN statements in explanation, summary, or recommendation.
        """
        ds = SafetyDecisionSystem()
        # Simulate strong specialist neural fake (Xception 99%, ViT 99%)
        q_res = QualityGateResult(is_suitable=True, face_detected=True, face_count=1, primary_face_bbox=(0, 0, 100, 100), blur_score=50.0)
        dec = ds.decide(
            raw_fake_prob=0.99,
            quality_result=q_res,
            forensic_result={"composite_forensic_score": 0.40, "suspicious_signal_count": 1},
            visual_analysis={
                "providers_ran": ["gemini_vision", "local_forensic"],
                "consensus_assessment": "DISAGREEMENT",
                "visual_synthetic_score": 0.35,
            }
        )

        self.assertEqual(dec.verdict, DecisionState.FAKE)
        self.assertEqual(dec.prediction, DecisionState.FAKE)
        self.assertFalse(dec.is_binary_fallback)
        self.assertNotIn("UNCERTAIN", dec.recommendation)
        self.assertIn("Deepfake manipulation flagged", dec.recommendation)

        # ImageAgent response formatting check
        agent = ImageAgent()
        resp = agent._format_response(
            decision=dec,
            quality_res=q_res,
            forensic_res={"composite_forensic_score": 0.40, "ela_analysis": {"ela_score": 0.15}},
            visual_res={"consensus_assessment": "DISAGREEMENT", "providers_ran": ["gemini_vision"]},
            filename="synthetic_test.jpg",
            size=10240,
            fmt="JPEG",
            processing_time=0.20,
            img_shape=(100, 100, 3),
            face_bbox=(0, 0, 100, 100),
            raw_xcep_p=0.99,
            raw_vit_p=0.99,
            raw_resnet_p=0.014,
        )

        self.assertEqual(resp["canonical_verdict"], DecisionState.FAKE)
        self.assertEqual(resp["verdict"], DecisionState.FAKE)
        self.assertNotIn("Evaluated as UNCERTAIN", resp["summary"])
        self.assertNotIn("Secondary manual verification is recommended", resp["summary"])
        self.assertIn("Deepfake manipulation flagged", resp["recommendation"])

        # FusionAgent formatting check
        context = AnalysisContext(analysis_id="test_fusion_consistency", uploaded_file="synthetic_test.jpg", media_type="image")
        context.image_agent_result = resp
        fa = FusionAgent()
        fused = fa.fuse(context)

        self.assertEqual(fused["canonical_verdict"], DecisionState.FAKE)
        self.assertEqual(fused["verdict"], DecisionState.FAKE)
        self.assertEqual(fused["primary_verdict"], DecisionState.FAKE)
        self.assertNotIn("Evaluated as UNCERTAIN", fused["explanation"])
        self.assertNotIn("Secondary manual verification is recommended", fused["explanation"])
        self.assertNotIn("Evaluated as UNCERTAIN", fused["summary"])
        self.assertIn("Deepfake manipulation flagged", fused["recommendation"])


if __name__ == "__main__":
    unittest.main()

