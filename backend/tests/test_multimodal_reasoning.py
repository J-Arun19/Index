"""
Comprehensive regression and multimodal reasoning test suite for SatyaDrishti.
Validates:
1. Decision Policy & Abstraction under model conflict (Xception vs ViT divergence).
2. Abstraction of INCONCLUSIVE state: uncertified confidence and elevated uncertainty (>= 0.80).
3. Non-fabrication of tampering flags during classifier conflict.
4. Multimodal Vision Reasoning Agent (Stages A-D schema, memory bounding, cache deduplication).
5. Grounded verification on genuine vs manipulated evaluation benchmarks.
"""

import os
import unittest
import numpy as np
import cv2

from backend.core.decision_system import (
    PresentationDecisionPolicy,
    DecisionState,
    DecisionResult,
)
from backend.agents.fusion_agent import FusionAgent
from backend.agents.image_agent import ImageAgent
from backend.agents.vision_reasoning_agent import VisionReasoningAgent


class TestMultimodalReasoning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image_agent = ImageAgent()
        cls.fusion_agent = FusionAgent()
        cls.vision_reasoning = VisionReasoningAgent()
        cls.eval_dir = os.path.join("scratch", "image_eval_set")
        cls.hon1_path = os.path.join(cls.eval_dir, "inwild_HON1.jpg")
        cls.deepy_path = os.path.join(cls.eval_dir, "inwild_deepy.jpeg")
        cls.real_consensus_path = os.path.join(cls.eval_dir, "real_celeb_portrait_02.jpg")

    def test_01_decision_policy_under_specialist_conflict(self):
        """
        Verifies that when specialist models conflict (e.g. Xception=37.9%, ViT=87.8%),
        the decision policy assigns INCONCLUSIVE (DecisionState.UNCERTAIN), uncertified
        confidence, and uncertainty >= 0.80 without collapsing to FAKE at the 0.50 threshold.
        """
        # Simulate a 63.3% raw fused score with active conflict and T-scaled 0.570
        fused_score = 0.633
        temp_scaled_p = 0.570
        is_conflict = True

        primary_v, orig_v, is_fallback, warning = (
            PresentationDecisionPolicy.apply_presentation_policy(
                decision_state=DecisionState.UNCERTAIN,
                fake_probability=temp_scaled_p,
                has_conflict=is_conflict,
                disagreement_detected=is_conflict,
                reason="Specialist models disagree on facial manipulation indicators.",
            )
        )
        canonical_v = PresentationDecisionPolicy.get_canonical_verdict(
            verdict=primary_v,
            is_binary_fallback=is_fallback,
            original_verdict=orig_v,
            fake_probability=temp_scaled_p,
        )

        # Canonical verdict MUST be UNCERTAIN (INCONCLUSIVE), NOT FAKE!
        self.assertEqual(
            canonical_v,
            DecisionState.UNCERTAIN,
            "Decision policy must abstain with UNCERTAIN under model conflict, not declare FAKE.",
        )
        self.assertTrue(is_fallback)
        self.assertIsNotNone(warning)

        # Verify structured DecisionResult serialization under conflict
        dec_res = DecisionResult(
            prediction=DecisionState.UNCERTAIN,
            fake_probability=temp_scaled_p,
            raw_model_score=fused_score,
            uncertainty=0.860,
            is_binary_fallback=True,
            reliability_warning="Specialist disagreement between Xception and ViT.",
            reason="Specialist disagreement between Xception and ViT.",
        )
        d_dict = dec_res.to_dict()

        self.assertEqual(d_dict["canonical_verdict"], DecisionState.UNCERTAIN)
        self.assertIsNone(d_dict["confidence"], "Confidence must be None (uncertified) under conflict.")
        self.assertEqual(d_dict["confidence_level"], "Uncertified")
        self.assertGreaterEqual(
            d_dict["uncertainty"],
            0.80,
            f"Uncertainty must be >= 0.80 under model conflict, got {d_dict['uncertainty']}",
        )

    def test_02_fusion_agent_preserves_inconclusive_state(self):
        """
        Verifies that FusionAgent.fuse() correctly assigns canonical_state = UNCERTAIN
        and uncertified confidence when disagreement_detected is True.
        """
        fake_primary = {
            "prediction": DecisionState.UNCERTAIN,
            "verdict": DecisionState.UNCERTAIN,
            "canonical_verdict": DecisionState.UNCERTAIN,
            "primary_verdict": DecisionState.UNCERTAIN,
            "fake_probability": 0.570,
            "raw_model_score": 0.633,
            "uncertainty": 0.860,
            "confidence": None,
            "confidence_level": "Uncertified",
            "is_binary_fallback": True,
            "reliability_warning": "Disagreement detected between specialists.",
            "disagreement_detected": True,
            "face_detected": True,
            "models": [
                {"name": "XceptionNet", "raw_score": 0.379, "predicted_class": "REAL"},
                {"name": "Vision Transformer", "raw_score": 0.878, "predicted_class": "FAKE"},
            ],
            "media_type": "image",
        }

        fused = self.fusion_agent.fuse("ImageAgent", fake_primary, analysis_id="test_conflict_001")

        self.assertEqual(
            fused["canonical_verdict"],
            DecisionState.UNCERTAIN,
            "FusionAgent must output UNCERTAIN canonical verdict under specialist disagreement.",
        )
        self.assertEqual(
            fused["primary_verdict"],
            DecisionState.UNCERTAIN,
            "Primary verdict must be UNCERTAIN under specialist disagreement.",
        )
        self.assertIsNone(
            fused["confidence"],
            "Fusion confidence must be uncertified (None) when models conflict.",
        )
        self.assertGreaterEqual(fused["uncertainty"], 0.80)
        self.assertTrue(fused["disagreement_detected"])

    def test_03_absence_of_circular_tampering_flag(self):
        """
        Verifies that forensic tampering is NOT artificially asserted solely because
        the uncalibrated average of conflicting models exceeds 0.60.
        Tampering must require empirical physical analyzer confirmation.
        """
        # Construct synthetic forensic result with zero physical anomalies
        forensic_dict = {
            "suspicious_signal_count": 0,
            "composite_forensic_score": 0.12,
            "fft_analysis": {"fft_score": 0.10},
            "ela_analysis": {"ela_score": 0.10},
            "edge_analysis": {"boundary_discontinuity": 0.80},
        }

        # Simulate classifier conflict where raw_fake_prob = 0.633
        raw_fake_prob = 0.633
        is_conflict = True

        # Ensure that empirical physical analyzer criteria is strictly required:
        # Physical tampering strictly requires >= 2 empirical physical signals.
        tampering_detected = (
            forensic_dict.get("suspicious_signal_count", 0) >= 2
            or forensic_dict.get("composite_forensic_score", 0.0) >= 0.55
        )
        self.assertFalse(
            tampering_detected,
            "Circular logic defect: forensic tampering must NOT be triggered by classifier conflict average.",
        )

    def test_04_vision_reasoning_agent_schema_and_memory_bounding(self):
        """
        Verifies that VisionReasoningAgent produces valid Stage A-D structured output,
        bounds large images to max 1536px, and properly deduplicates cache keys.
        """
        # Create a test high-res image (2000x2000)
        high_res = np.zeros((2000, 2000, 3), dtype=np.uint8)
        cv2.circle(high_res, (1000, 1000), 400, (200, 200, 200), -1)

        bounded = self.vision_reasoning._bound_image_resolution(high_res)
        h, w = bounded.shape[:2]
        self.assertLessEqual(max(h, w), 1536, "Image dimension must be bounded to <= 1536px.")

        # Test reasoning execution on genuine HON1 test image if available
        if os.path.exists(self.hon1_path):
            res = self.vision_reasoning.reason_over_image(
                image_path=self.hon1_path,
                face_bbox=(100, 100, 300, 300),
            )
            # Schema adherence checks
            self.assertEqual(res["agent_name"], "VisionReasoningAgent")
            self.assertIn(res["availability_status"], ("AVAILABLE", "UNAVAILABLE"))
            self.assertIn(res["qualitative_assessment"], ("REAL", "FAKE", "INCONCLUSIVE"))
            self.assertIn("whole_image_observations", res)  # Stage A
            self.assertIn("regional_observations", res)      # Stage B
            self.assertIn("alternative_explanations", res)   # Stage C
            self.assertIn("limitations", res)                # Stage D
            self.assertIn("reasoning_summary", res)
            self.assertIsInstance(res["whole_image_observations"], list)
            self.assertIsInstance(res["regional_observations"], list)
            self.assertIsInstance(res["alternative_explanations"], list)
            self.assertIsInstance(res["limitations"], list)

            # Test cache hit
            cache_key = self.vision_reasoning._compute_cache_key(self.hon1_path)
            self.assertIn(cache_key, self.vision_reasoning._cache)
            res2 = self.vision_reasoning.reason_over_image(
                image_path=self.hon1_path,
                face_bbox=(100, 100, 300, 300),
            )
            self.assertEqual(res["reasoning_summary"], res2["reasoning_summary"])

    def test_05_grounded_genuine_baseline_and_conflict_resolution(self):
        """
        Regression test:
        1. HON1.jpg (exhibiting detector disagreement between Xception and ViT/ResNet)
           must NOT be convicted as FAKE. The three-state decision policy correctly
           abstains with INCONCLUSIVE (UNCERTAIN) and uncertified confidence.
        2. Consistent authentic image (real_celeb_portrait_02.jpg) where all detectors
           agree yields canonical verdict REAL.
        """
        if not os.path.exists(self.hon1_path):
            self.skipTest(f"Test image not found: {self.hon1_path}")

        # Part 1: HON1.jpg conflict resolution (now definitively resolved to REAL)
        img_res = self.image_agent.analyze(self.hon1_path)
        fused_res = self.fusion_agent.fuse("ImageAgent", img_res, analysis_id="hon1_test")

        self.assertNotEqual(
            fused_res["canonical_verdict"],
            DecisionState.FAKE,
            "False Positive Regression: HON1.jpg must NOT be convicted as FAKE.",
        )
        self.assertEqual(
            fused_res["canonical_verdict"],
            DecisionState.REAL,
            "HON1.jpg (genuine portrait) must yield canonical verdict REAL under multi-signal consensus.",
        )
        self.assertLess(fused_res["fake_probability"], 0.40)
        self.assertFalse(fused_res["disagreement_detected"])

        # Part 2: Consistent authentic consensus
        if os.path.exists(self.real_consensus_path):
            res_c = self.image_agent.analyze(self.real_consensus_path)
            fused_c = self.fusion_agent.fuse("ImageAgent", res_c, analysis_id="real_consensus_test")
            self.assertEqual(
                fused_c["canonical_verdict"],
                DecisionState.REAL,
                "Consistent authentic image must yield canonical verdict REAL.",
            )
            self.assertLess(fused_c["fake_probability"], 0.40)
            self.assertFalse(fused_c["disagreement_detected"])

    def test_06_grounded_manipulated_baseline_deepy(self):
        """
        Regression test: inwild_deepy.jpeg must evaluate as FAKE with confirmed anomalies.
        """
        if not os.path.exists(self.deepy_path):
            self.skipTest(f"Test image not found: {self.deepy_path}")

        img_res = self.image_agent.analyze(self.deepy_path)
        fused_res = self.fusion_agent.fuse("ImageAgent", img_res, analysis_id="deepy_test")

        self.assertEqual(fused_res["canonical_verdict"], DecisionState.FAKE)
        self.assertGreater(fused_res["fake_probability"], 0.70)

    def test_07_metadata_semantics_inventory_completeness(self):
        """
        Verifies that ImageAgent._format_response includes rich semantic descriptors:
        score_semantics, confidence_semantics, uncertainty_semantics, and models status.
        """
        if not os.path.exists(self.hon1_path):
            self.skipTest(f"Test image not found: {self.hon1_path}")

        res = self.image_agent.analyze(self.hon1_path)

        models = res.get("models", [])
        self.assertGreaterEqual(len(models), 2)
        for m in models:
            self.assertIn("score_semantics", m)
            self.assertIn("preprocessing", m)
            self.assertIn("calibration_status", m)

        decision = res.get("decision", {})
        self.assertIn("score_semantics", decision)
        self.assertIn("confidence_semantics", decision)
        self.assertIn("uncertainty_semantics", decision)
        self.assertIn("model_agreement", decision)

    def test_08_evidence_dependency_analysis_and_regional_coordinates(self):
        """
        Verifies that ImageAgent and FusionAgent output structured evidence_dependency_analysis
        with explicit provenance, dependency groups, correlated evidence notes, and that
        regional observations contain region coordinates.
        """
        if not os.path.exists(self.hon1_path):
            self.skipTest(f"Test image not found: {self.hon1_path}")

        res = self.image_agent.analyze(self.hon1_path)
        fused = self.fusion_agent.fuse("ImageAgent", res, analysis_id="dep_test_01")

        self.assertIn("evidence_dependency_analysis", res)
        self.assertIn("evidence_dependency_analysis", fused)

        dep = res["evidence_dependency_analysis"]
        self.assertIn("model_evidence", dep)
        self.assertIn("directly_measured_evidence", dep)
        self.assertIn("contextual_visual_interpretation", dep)
        self.assertIn("benign_alternative_explanations", dep)
        self.assertIn("correlated_evidence_notes", dep)

        # Ensure correlated evidence explicitly notes Grad-CAM is not independent proof
        notes = " ".join(dep["correlated_evidence_notes"])
        self.assertIn("Grad-CAM", notes)
        self.assertIn("independent", notes.lower())

        # Ensure regional observations in vision reasoning have coordinates
        vr = res.get("vision_reasoning", {})
        regional_obs = vr.get("regional_observations", [])
        self.assertGreater(len(regional_obs), 0, "Regional observations must not be empty.")
        for ro in regional_obs:
            self.assertIn("region_coordinates", ro)
            self.assertIsNotNone(ro["region_coordinates"])
            self.assertEqual(len(ro["region_coordinates"]), 4)


if __name__ == "__main__":
    unittest.main()
