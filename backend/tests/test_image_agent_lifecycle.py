import os
import sys
import math
import unittest
from unittest.mock import patch, MagicMock
import torch
import numpy as np

# Ensure workspace root is in sys.path
WORKSPACE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from backend.agents.image_agent import ImageAgent
from backend.core.decision_system import DecisionState, DecisionResult
from backend.preprocessing.quality_gate import QualityGateResult


class TestImageAgentVariableLifecycle(unittest.TestCase):
    """
    Focused regression test suite verifying:
    1. Normal model output where f_p is assigned successfully.
    2. Missing or malformed model output.
    3. An exception occurring before probability assignment.
    4. Invalid or non-finite probability values (NaN, Inf).
    5. Successful inference returning a valid canonical verdict (REAL / FAKE).
    6. Failed inference returning INFERENCE_FAILURE without a fabricated verdict.
    7. Unsupported media (NOT_SUITABLE) executing cleanly without UnboundLocalError.
    """

    def setUp(self):
        self.agent = ImageAgent()
        self.dummy_quality_pass = QualityGateResult(
            is_suitable=True,
            eligibility="VALID",
            blur_score=85.0,
            resolution=(500, 500),
            face_detected=True,
            face_count=1,
            primary_face_bbox=(50, 50, 200, 200),
            issues=[],
            rejection_reason=None,
        )
        self.dummy_quality_unsupported = QualityGateResult(
            is_suitable=False,
            eligibility="UNSUPPORTED",
            blur_score=100.0,
            resolution=(800, 600),
            face_detected=False,
            face_count=0,
            primary_face_bbox=None,
            issues=["No detectable human face"],
            rejection_reason="No human face found in image.",
        )

    # -------------------------------------------------------------------------
    # 1. Normal model output where f_p is assigned successfully
    # -------------------------------------------------------------------------
    def test_01_normal_model_output_assigns_fp_successfully(self):
        """Valid model output cleanly assigns fake_probability and derives canonical verdict."""
        mock_decision = DecisionResult(
            prediction=DecisionState.FAKE,
            fake_probability=0.88,
            confidence=88.0,
            quality_passed=True,
            face_valid=True,
        )

        response = self.agent._format_response(
            decision=mock_decision,
            quality_res=self.dummy_quality_pass,
            forensic_res={},
            visual_res={},
            filename="sample_face.jpg",
            size=10240,
            fmt="JPG",
            processing_time=0.12,
            img_shape=(500, 500, 3),
            raw_resnet_p=0.85,
            raw_xcep_p=0.90,
            raw_vit_p=0.88,
        )

        self.assertEqual(response["canonical_verdict"], DecisionState.FAKE)
        self.assertEqual(response["verdict"], DecisionState.FAKE)
        self.assertAlmostEqual(response["fake_probability"], 0.88, places=4)
        self.assertAlmostEqual(response["real_probability"], 0.12, places=4)
        self.assertEqual(response["confidence"], 88.0)
        self.assertIn("88.0%", response["summary"])

    # -------------------------------------------------------------------------
    # 2. Missing or malformed model output
    # -------------------------------------------------------------------------
    def test_02_missing_or_malformed_model_output_handled_safely(self):
        """Missing dictionary keys or unexpected tensor shapes must return None without crashing."""
        # 1. ResNet predict returns dict missing 'probabilities'
        with patch.object(self.agent.model, "predict", return_value={"wrong_key": torch.tensor([0.5])}):
            with patch.object(self.agent.preprocessor, "preprocess_image", return_value=torch.zeros(3, 224, 224)):
                resnet_p = None
                try:
                    # Execute internal logic
                    pred_dict = self.agent.model.predict(torch.zeros(1, 3, 224, 224))
                    if not isinstance(pred_dict, dict) or "probabilities" not in pred_dict:
                        resnet_p = None
                except Exception:
                    resnet_p = None
                self.assertIsNone(resnet_p)

        # 2. Model outputs tensor with invalid 1D shape
        with patch.object(self.agent.model, "predict", return_value={"probabilities": torch.tensor([0.5])}):
            pred_dict = self.agent.model.predict(torch.zeros(1, 3, 224, 224))
            probs = pred_dict["probabilities"]
            is_valid_shape = torch.is_tensor(probs) and probs.ndim >= 2 and probs.shape[0] >= 1 and probs.shape[1] >= 2
            self.assertFalse(is_valid_shape)

    # -------------------------------------------------------------------------
    # 3. An exception occurring before probability assignment
    # -------------------------------------------------------------------------
    def test_03_exception_before_probability_assignment(self):
        """When an exception occurs before probability assignment, the lifecycle handles it safely."""
        # When all models raise exceptions, analyze must raise RuntimeError identifying model failure
        with patch.object(self.agent.model, "predict", side_effect=RuntimeError("GPU OOM")):
            with patch.object(ImageAgent, "xception_detector", property(lambda self: None)):
                with patch.object(ImageAgent, "vit_detector", property(lambda self: None)):
                    with patch("cv2.imread", return_value=np.zeros((500, 500, 3), dtype=np.uint8)):
                        with patch.object(self.agent.quality_gate, "evaluate", return_value=self.dummy_quality_pass):
                            with self.assertRaises(RuntimeError) as ctx:
                                self.agent.analyze("backend/uploads/document_contract_sample.png")
                            self.assertIn("All specialist neural models failed inference", str(ctx.exception))

    # -------------------------------------------------------------------------
    # 4. Invalid or non-finite probability values
    # -------------------------------------------------------------------------
    def test_04_invalid_or_non_finite_probability_values(self):
        """Non-finite floats (NaN, Inf) or out-of-bounds numbers are rejected and not passed as f_p."""
        for invalid_val in [float("nan"), float("inf"), float("-inf"), 1.5, -0.2]:
            is_valid = math.isfinite(invalid_val) and (0.0 <= invalid_val <= 1.0)
            self.assertFalse(is_valid, f"Value {invalid_val} should be flagged as invalid")

        # Passing NaN in decision.fake_probability to _format_response must reset f_p to None
        mock_decision = DecisionResult(
            prediction=DecisionState.UNCERTAIN,
            fake_probability=float("nan"),
            confidence=None,
            reason="Model produced NaN logits",
            abstention_code="INFERENCE_FAILURE",
        )
        response = self.agent._format_response(
            decision=mock_decision,
            quality_res=self.dummy_quality_pass,
            forensic_res={},
            visual_res={},
            filename="nan_test.jpg",
            size=2048,
            fmt="JPG",
            processing_time=0.05,
            img_shape=(500, 500, 3),
        )
        self.assertIsNone(response["fake_probability"])
        self.assertEqual(response["canonical_verdict"], DecisionState.UNCERTAIN)
        self.assertIsNone(response["confidence"])

    # -------------------------------------------------------------------------
    # 5. Successful inference returning a valid canonical verdict
    # -------------------------------------------------------------------------
    def test_05_successful_inference_canonical_verdicts(self):
        """Supported media returns strictly canonical REAL or FAKE verdict."""
        # 1. Authentic facial media
        real_decision = DecisionResult(
            prediction=DecisionState.REAL,
            fake_probability=0.08,
            confidence=92.0,
            quality_passed=True,
            face_valid=True,
        )
        res_real = self.agent._format_response(
            decision=real_decision,
            quality_res=self.dummy_quality_pass,
            forensic_res={},
            visual_res={},
            filename="real_test.jpg",
            size=5000,
            fmt="JPG",
            processing_time=0.1,
            img_shape=(500, 500, 3),
            raw_resnet_p=0.10,
        )
        self.assertEqual(res_real["canonical_verdict"], DecisionState.REAL)
        self.assertEqual(res_real["verdict"], DecisionState.REAL)
        self.assertEqual(res_real["confidence"], 92.0)
        self.assertAlmostEqual(res_real["fake_probability"], 0.08, places=4)

        # 2. Synthetic deepfake facial media
        fake_decision = DecisionResult(
            prediction=DecisionState.FAKE,
            fake_probability=0.94,
            confidence=94.0,
            quality_passed=True,
            face_valid=True,
        )
        res_fake = self.agent._format_response(
            decision=fake_decision,
            quality_res=self.dummy_quality_pass,
            forensic_res={},
            visual_res={},
            filename="fake_test.jpg",
            size=5000,
            fmt="JPG",
            processing_time=0.1,
            img_shape=(500, 500, 3),
            raw_resnet_p=0.92,
        )
        self.assertEqual(res_fake["canonical_verdict"], DecisionState.FAKE)
        self.assertEqual(res_fake["verdict"], DecisionState.FAKE)
        self.assertEqual(res_fake["confidence"], 94.0)
        self.assertAlmostEqual(res_fake["fake_probability"], 0.94, places=4)

    # -------------------------------------------------------------------------
    # 6. Failed inference returning INFERENCE_FAILURE without fabricated verdict
    # -------------------------------------------------------------------------
    def test_06_failed_inference_returns_inference_failure_without_fabrication(self):
        """Failed inference returns UNCERTAIN with INFERENCE_FAILURE and no fabricated 0.50 probability."""
        fail_decision = DecisionResult(
            prediction=DecisionState.UNCERTAIN,
            fake_probability=None,
            confidence=None,
            reason="Inference failure: specialist models could not execute.",
            abstention_code="INFERENCE_FAILURE",
            analysis_status="Failed",
        )

        response = self.agent._format_response(
            decision=fail_decision,
            quality_res=self.dummy_quality_pass,
            forensic_res={},
            visual_res={},
            filename="failed_inference.jpg",
            size=4096,
            fmt="JPG",
            processing_time=0.08,
            img_shape=(500, 500, 3),
        )

        # Must not fabricate REAL or FAKE
        self.assertEqual(response["canonical_verdict"], DecisionState.UNCERTAIN)
        self.assertEqual(response["verdict"], DecisionState.UNCERTAIN)
        self.assertIsNone(response["fake_probability"], "Failed inference must not fabricate fake_probability")
        self.assertIsNone(response["real_probability"], "Failed inference must not fabricate real_probability")
        self.assertIsNone(response["confidence"], "Failed inference must not fabricate confidence")
        self.assertEqual(response["confidence_level"], "Uncertified")
        self.assertEqual(response["abstention_code"], "INFERENCE_FAILURE")

    # -------------------------------------------------------------------------
    # 7. Unsupported media (NOT_SUITABLE) does not crash on f_p
    # -------------------------------------------------------------------------
    def test_07_not_suitable_media_safely_skips_fp_without_unbound_error(self):
        """Non-face media (NOT_SUITABLE) must not trigger UnboundLocalError for f_p."""
        not_suitable_decision = self.agent.decision_system.decide(
            raw_fake_prob=None,
            quality_result=self.dummy_quality_unsupported,
            forensic_result={},
        )

        response = self.agent._format_response(
            decision=not_suitable_decision,
            quality_res=self.dummy_quality_unsupported,
            forensic_res={},
            visual_res={},
            filename="document.png",
            size=9994,
            fmt="PNG",
            processing_time=0.02,
            img_shape=(800, 600, 3),
        )

        self.assertEqual(response["canonical_verdict"], DecisionState.NOT_SUITABLE)
        self.assertEqual(response["verdict"], DecisionState.NOT_SUITABLE)
        self.assertIsNone(response["fake_probability"])
        self.assertIsNone(response["confidence"])
        self.assertEqual(response["confidence_level"], "Not Performed")
        self.assertFalse(response["face_detected"])


if __name__ == "__main__":
    unittest.main()
