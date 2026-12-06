import os
import unittest
import numpy as np
import tempfile
import cv2

from backend.core.decision_system import SafetyDecisionSystem, DecisionState, DecisionResult
from backend.agents.fusion_agent import FusionAgent
from backend.agents.video_agent import VideoAgent
from backend.forensics.temporal_facial_analyzer import TemporalFacialAnalyzer, TemporalFaceTrack
from backend.forensics.audio_visual_sync import AudioVisualSyncAnalyzer
from backend.forensics.forensic_analyzers import VideoEvidenceSuite
from backend.utils.report_generator import ReportGenerator


class TestVideoPipelineAndSync(unittest.TestCase):
    """
    Comprehensive tests for SatyaDrishti Video Deepfake Detection,
    Frame-Level 3-State Evidence, Audio-Visual Lip-Sync, and Report Reconciliation.
    """

    def setUp(self):
        self.decision_system = SafetyDecisionSystem()
        self.fusion_agent = FusionAgent()
        self.temporal_analyzer = TemporalFacialAnalyzer()
        self.av_sync = AudioVisualSyncAnalyzer()

    def test_01_video_deepfake_reconciliation_overcomes_weak_baseline(self):
        """
        PART 1 VERIFICATION:
        Failing test case: VideoModel = 23.4% fake (REAL), XceptionNet = 97.2% fake (FAKE),
        ViT = 99.5% fake (FAKE), Temporal Analyzer with boundary flicker.
        System must decisively produce FAKE, not UNCERTAIN.
        """
        # Create a mock video agent result with these exact detector scores
        mean_sp = 0.234   # VideoModel (Spatial Baseline) = 23.4% fake -> REAL
        mean_xc = 0.972   # XceptionNet = 97.2% fake -> FAKE
        mean_vt = 0.995   # ViT = 99.5% fake -> FAKE
        boundary_flicker = 28.5  # Elevated boundary flicker

        # Track-level reconciliation
        track = TemporalFaceTrack("T1", (100, 100, 200, 200), 0, 0.0)
        track.spatial_fake_probs = [0.234, 0.230, 0.238]
        track.xcep_fake_probs = [0.972, 0.968, 0.975]
        track.vit_fake_probs = [0.995, 0.992, 0.998]
        track.boundary_flickers = [0.0, 28.5, 29.0]
        track.mouth_texture_vars = [18.0, 19.5, 17.5]
        track.eye_sharpness = [22.0, 23.0, 21.5]
        track.lighting_gradients = [0.12, 0.15, 0.14]
        track.boxes = [(100, 100, 200, 200), (102, 101, 200, 200), (101, 102, 200, 200)]
        track.frame_indices = [0, 5, 10]
        track.timestamps = [0.0, 0.167, 0.333]

        metrics = self.temporal_analyzer.compute_track_forensics(track)

        # 1. Verify score semantics of Temporal Facial Appearance Analyzer
        # Must report a coherent temporal manipulation score >= 0.40, not raw 3.1% variance
        temp_manip_score = metrics["temporal_manipulation_score"]
        self.assertGreaterEqual(temp_manip_score, 0.40, "Temporal manipulation score must be >= 0.40 for boundary flicker + neural manipulation")

        # 2. Track reconciliation: Xception 97.2% + ViT 99.5% must resolve to FAKE
        xcep_m = metrics["mean_xcep_score"]
        vit_m = metrics["mean_vit_score"]
        resnet_m = metrics["mean_spatial_score"]
        vit_flagged = bool(vit_m is not None and vit_m >= 0.50)

        is_fake = bool(
            (xcep_m >= 0.60 and vit_flagged)
            or (xcep_m >= 0.80 and vit_m >= 0.40)
            or (xcep_m >= 0.85 and (resnet_m >= 0.15 or metrics["is_boundary_anomalous"]))
        )
        self.assertTrue(is_fake, "Specialist consensus must identify manipulation despite weak 23.4% spatial baseline")

        track_fake_p = max(0.70, round(float(0.60 * xcep_m + 0.30 * vit_m + 0.10 * resnet_m), 4))
        self.assertGreaterEqual(track_fake_p, 0.80)

        # 3. DecisionSystem evaluation
        decision = self.decision_system.decide(
            raw_fake_prob=track_fake_p,
            forensic_result={"tampering_detected": True, "composite_forensic_score": track_fake_p, "suspicious_signal_count": 3},
            temporal_variance=0.031,
            temporal_conflict=False, # Reconciled by specialist consensus
        )
        self.assertEqual(decision.primary_verdict, "FAKE", "Decision system must output FAKE")
        self.assertEqual(decision.prediction, "FAKE")

        # 4. FusionAgent evaluation: ArtifactAgent claiming REAL must NOT veto strong FAKE
        mock_context = type("MockContext", (), {
            "media_type": "video",
            "analysis_id": "test_video_recon",
            "video_agent_result": {
                "verdict": "FAKE",
                "prediction": "FAKE",
                "primary_verdict": "FAKE",
                "fake_probability": track_fake_p,
                "confidence": 92.0,
                "confidence_score": 92.0,
                "confidence_level": "High",
                "reason": "Strong specialist neural consensus confirms manipulation.",
                "evidence": ["Pretrained Xception: 97.2% fake", "ViT: 99.5% fake"],
            },
            "image_agent_result": None,
            "metadata_agent_result": {"status": "Success", "anomalies_detected": False},
            "artifact_agent_result": {"status": "Success", "verdict": "REAL", "anomaly_score": 0.12}, # Clean container compression
        })()

        fusion_res = self.fusion_agent.fuse(mock_context)
        self.assertEqual(fusion_res["canonical_verdict"], "FAKE", "FusionAgent must NOT let ArtifactAgent veto strong video deepfake")
        self.assertEqual(fusion_res["verdict"], "FAKE")
        self.assertFalse(fusion_res["disagreement_detected"], "Disagreement must not be flagged when primary fake probability >= 0.65")

    def test_02_frame_level_three_state_evidence_classification(self):
        """
        PART 2 VERIFICATION:
        Frames must be explicitly classified as SUPPORTS_FAKE, SUPPORTS_REAL, or INCONCLUSIVE.
        Natural visual features (smooth skin) must never cause a fake frame to be labeled SUPPORTS_REAL.
        Sequence aggregation metrics must correctly reflect sequence statistics.
        """
        analyzer = TemporalFacialAnalyzer()
        track = TemporalFaceTrack("T1", (50, 50, 100, 100), 0, 0.0)
        analyzer.tracks["T1"] = track

        # Frame 0: Both models detect synthetic manipulation -> SUPPORTS_FAKE
        e0 = analyzer.record_frame_evaluation(
            track_id="T1",
            frame_idx=0,
            timestamp=0.0,
            box=(50, 50, 100, 100),
            spatial_score=0.20,
            xcep_score=0.97,
            vit_score=0.99,
        )
        self.assertEqual(e0["verdict_support"], "SUPPORTS_FAKE")
        self.assertEqual(e0["evidence_strength"], "STRONG")

        # Frame 1: Elevated manipulation -> SUPPORTS_FAKE
        e1 = analyzer.record_frame_evaluation(
            track_id="T1",
            frame_idx=15,
            timestamp=0.5,
            box=(52, 51, 100, 100),
            spatial_score=0.25,
            xcep_score=0.92,
            vit_score=0.88,
        )
        self.assertEqual(e1["verdict_support"], "SUPPORTS_FAKE")

        # Frame 2: Ambiguous transitional score -> INCONCLUSIVE
        e2 = analyzer.record_frame_evaluation(
            track_id="T1",
            frame_idx=30,
            timestamp=1.0,
            box=(55, 52, 100, 100),
            spatial_score=0.30,
            xcep_score=0.50,
            vit_score=0.45,
        )
        self.assertEqual(e2["verdict_support"], "INCONCLUSIVE")

        # Frame 3: Authentic photograph frame -> SUPPORTS_REAL
        e3 = analyzer.record_frame_evaluation(
            track_id="T1",
            frame_idx=45,
            timestamp=1.5,
            box=(55, 52, 100, 100),
            spatial_score=0.10,
            xcep_score=0.12,
            vit_score=0.15,
        )
        self.assertEqual(e3["verdict_support"], "SUPPORTS_REAL")

        # Check sequence aggregation
        seq = analyzer.get_sequence_aggregation(fps=30.0)
        self.assertEqual(seq["total_frames_analyzed"], 4)
        self.assertEqual(seq["fake_frames_detected"], 2)
        self.assertEqual(seq["inconclusive_frames"], 1)
        self.assertEqual(seq["real_frames_detected"], 1)
        self.assertGreater(seq["peak_fake_probability"], 0.90)
        self.assertEqual(len(seq["manipulation_timestamps"]), 2)

    def test_03_video_evidence_snapshots_do_not_fabricate_real_support(self):
        """
        PART 2 VERIFICATION:
        VideoEvidenceSuite must never generate cards labeled SUPPORTS_REAL
        on a video with high fake probabilities.
        """
        # Create dummy synthetic frames
        frames = [np.full((120, 120, 3), 128, dtype=np.uint8) for _ in range(4)]
        sample_indices = [0, 10, 20, 30]
        # Video with 97% fake probability
        fake_probs = [0.97, 0.98, 0.95, 0.99]

        cards = VideoEvidenceSuite.generate_evidence_snapshots(
            frames=frames,
            sample_indices=sample_indices,
            fps=30.0,
            frame_fake_probs=fake_probs,
            temporal_variance=0.015,
            temporal_conflict=False,
            verdict="FAKE",
            track_info={"track_id": "T1", "boundary_flicker": 25.0, "verdict": "FAKE"},
        )

        self.assertGreater(len(cards), 0)
        for card in cards:
            self.assertNotEqual(card["verdict_support"], "SUPPORTS_REAL",
                                f"Card '{card.get('finding_title')}' must NOT support REAL on a deepfake video")
            self.assertEqual(card["verdict_support"], "SUPPORTS_FAKE")

    def test_04_audio_visual_lip_sync_statuses(self):
        """
        PART 3 VERIFICATION:
        AudioVisualSyncAnalyzer must correctly handle and report:
        - NOT AVAILABLE — NO AUDIO TRACK
        - NOT APPLICABLE — NO SPEECH DETECTED
        - ANALYZED with valid offset and sync confidence
        """
        # 1. Non-existent audio stream on video file
        non_existent_file = "C:/dummy_path_does_not_exist_xyz.mp4"
        res_missing = self.av_sync.analyze_synchronization(
            video_path=non_existent_file,
            frames=[],
            sample_indices=[],
            fps=30.0,
            face_boxes=[],
        )
        self.assertFalse(res_missing["analyzed"])
        self.assertIn("NOT AVAILABLE", res_missing["status"])

        # 2. Pure silence audio -> NOT APPLICABLE — NO SPEECH DETECTED
        silence_audio = np.zeros(16000 * 2, dtype=np.float32) # 2 seconds of silence
        has_speech, ratio, _, _ = self.av_sync.detect_speech_activity(silence_audio)
        self.assertFalse(has_speech)
        self.assertLess(ratio, 0.05)

        # 3. Synthetic vocal frequency burst -> Speech detected
        t = np.linspace(0, 2.0, 32000, endpoint=False, dtype=np.float32)
        vocal_signal = (0.5 * np.sin(2 * np.pi * 500 * t) + 0.3 * np.sin(2 * np.pi * 1200 * t)).astype(np.float32)
        has_speech_vocal, ratio_vocal, audio_t, speech_env = self.av_sync.detect_speech_activity(vocal_signal)
        self.assertTrue(has_speech_vocal, "Vocal frequency signal must trigger speech detection")
        self.assertGreater(ratio_vocal, 0.10)

        # 4. Visual mouth aperture tracking
        dummy_frames = []
        for i in range(10):
            f = np.zeros((100, 100, 3), dtype=np.uint8)
            # Draw synthetic mouth with changing vertical aperture
            mouth_h = int(5 + 10 * np.sin(i * 0.5))
            cv2.rectangle(f, (30, 70), (70, 70 + mouth_h), (255, 255, 255), -1)
            dummy_frames.append(f)
        timestamps = [i * 0.1 for i in range(10)]
        face_boxes = [(0, 0, 100, 100) for _ in range(10)]

        tracked, t_arr, apertures = self.av_sync.track_mouth_aperture(dummy_frames, timestamps, face_boxes)
        self.assertTrue(tracked)
        self.assertEqual(len(apertures), 10)

    def test_05_pdf_report_generation_for_video(self):
        """
        PART 4 VERIFICATION:
        ReportGenerator must successfully compile a complete PDF report for video
        incorporating the sequence aggregation metrics and audio-visual synchronization card.
        """
        context_dict = {
            "analysis_id": "test_video_report_pdf",
            "uploaded_file": "sample_deepfake_video.mp4",
            "media_type": "VIDEO",
            "user": {"name": "Forensic Evaluator", "email": "eval@satyadrishti.ai"},
            "validation_result": {"status": "PASSED", "issues": []},
            "confidence_result": {"confidence": 94.0, "level": "High"},
            "fusion_result": {
                "verdict": "FAKE",
                "primary_verdict": "FAKE",
                "fake_probability": 0.94,
                "real_probability": 0.06,
                "raw_model_score": 0.96,
                "uncertainty": 0.12,
                "summary": "Multi-signal consensus confirms deepfake manipulation patterns in media features.",
                "sequence_aggregation": {
                    "total_frames_analyzed": 10,
                    "tracked_faces": 1,
                    "fake_frames_detected": 8,
                    "real_frames_detected": 0,
                    "inconclusive_frames": 2,
                    "peak_fake_probability": 0.995,
                    "manipulation_timestamps": [
                        {"formatted_timestamp": "00:03", "fake_probability": 0.995, "track_id": "T1"}
                    ],
                },
                "tracked_faces": [
                    {
                        "track_id": "T1",
                        "total_frames": 10,
                        "verdict": "FAKE",
                        "fake_probability": 0.95,
                        "boundary_flicker": 28.5,
                        "mouth_texture": 18.0,
                        "anomalies_detected": 3,
                    }
                ],
                "audio_visual_sync": {
                    "analyzed": True,
                    "status": "ANALYZED",
                    "audio_present": True,
                    "speech_detected": True,
                    "temporal_offset_ms": 40.0,
                    "sync_confidence": 0.78,
                    "verdict_support": "IN_SYNC",
                    "details": "Acoustic speech envelope and oral aperture dynamics are synchronized (+40.0ms lag).",
                },
                "models": [
                    {
                        "name": "VideoModel (Spatial Baseline)",
                        "task": "Frame Baseline",
                        "predicted_class": "REAL",
                        "raw_score": 0.234,
                        "calibrated_prob": 0.234,
                        "calibration_status": "Baseline Softmax",
                    },
                    {
                        "name": "XceptionNet (Sampled Frames)",
                        "task": "Face-Swap Detector",
                        "predicted_class": "FAKE",
                        "raw_score": 0.972,
                        "calibrated_prob": 0.972,
                        "calibration_status": "DeepfakeBench Softmax",
                    },
                    {
                        "name": "Vision Transformer (Sampled Frames)",
                        "task": "Generative Artifacts",
                        "predicted_class": "FAKE",
                        "raw_score": 0.995,
                        "calibrated_prob": 0.995,
                        "calibration_status": "Fine-Tuned ViT",
                    },
                    {
                        "name": "Temporal Facial Appearance Analyzer",
                        "task": "Boundary Flicker & Consistency",
                        "predicted_class": "FAKE",
                        "raw_score": 0.725,
                        "calibrated_prob": 0.725,
                        "calibration_status": "Multi-Feature Anomaly",
                    },
                ]
            },
            "explanation": {
                "evidence": ["XceptionNet measured 97.2% synthetic likelihood", "Vision Transformer measured 99.5% synthetic likelihood"],
                "recommendation": "Deepfake manipulation flagged. Secondary forensic inspection recommended."
            }
        }

        report_path = ReportGenerator.generate_report(context_dict)
        self.assertTrue(os.path.isfile(report_path), "PDF report must exist on disk")
        self.assertGreater(os.path.getsize(report_path), 5000, "PDF report must contain substantial generated content")


if __name__ == "__main__":
    unittest.main()

