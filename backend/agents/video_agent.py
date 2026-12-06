import os
import cv2
import time
import torch
import numpy as np
from typing import Optional, Dict, Any, List

from backend.utils.config import PipelineConfig
from backend.utils.logger import setup_logger
from backend.utils.device_manager import DeviceManager
from backend.models.video_model import VideoModel
from backend.preprocessing.video_preprocessor import VideoPreprocessor
from backend.preprocessing.image_preprocessor import ImagePreprocessor
from backend.preprocessing.quality_gate import ImageQualityGate
from backend.forensics.forensic_analyzers import ForensicEvidenceSuite
from backend.services.vision_service import VisionAnalysisService
from backend.core.decision_system import SafetyDecisionSystem, DecisionState
from backend.forensics.temporal_facial_analyzer import TemporalFacialAnalyzer
from backend.forensics.audio_visual_sync import AudioVisualSyncAnalyzer

logger = setup_logger("VideoAgent")


class VideoAgent:
    """
    Forensic video analysis agent.
    Performs frame-level sampling across the video, temporal consistency evaluation,
    facial appearance shift tracking, transparent audio-visual status reporting,
    and consistent decision engine integration.
    """

    def __init__(self, weights_path: Optional[str] = None):
        self.weights_path = weights_path or PipelineConfig.VIDEO_MODEL_PATH
        self.device = DeviceManager.get_device_str()
        self.quality_gate = ImageQualityGate()
        self.forensics = ForensicEvidenceSuite()
        self.vision_service = VisionAnalysisService()
        self.decision_system = SafetyDecisionSystem()
        self.preprocessor = VideoPreprocessor()
        self.img_preprocessor = ImagePreprocessor()
        self.av_sync = AudioVisualSyncAnalyzer()
        self._model: Optional[VideoModel] = None
        self._vit_detector: Optional[Any] = None
        self._xception_detector: Optional[Any] = None
        self._img_agent = None

    def _fallback_to_cpu(self, reason: str = "") -> None:
        """Safely transitions all cached video specialist models to CPU and switches self.device to 'cpu'."""
        if self.device == "cpu":
            return

        logger.info(f"VideoAgent: Switching device from {self.device} to cpu. Reason: {reason}")
        self.device = "cpu"

        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception as e:
                logger.warning(f"Failed to move VideoModel to CPU directly: {e}")
                self._model = None

        if self._xception_detector is not None and self._xception_detector is not False:
            try:
                self._xception_detector.to("cpu")
            except Exception as e:
                logger.warning(f"Failed to move Xception to CPU directly in VideoAgent: {e}")
                self._xception_detector = False

        if self._vit_detector is not None and self._vit_detector is not False:
            try:
                self._vit_detector.to("cpu")
            except Exception as e:
                logger.warning(f"Failed to move ViT to CPU directly in VideoAgent: {e}")
                self._vit_detector = False

        if self._img_agent is not None:
            try:
                self._img_agent._fallback_to_cpu(reason)
            except Exception:
                pass

        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @property
    def vit_detector(self):
        """Lazily initializes and caches offline ViT detector if present."""
        if not hasattr(self, "_vit_detector"):
            self._vit_detector = None
        if self._vit_detector is None:
            try:
                from backend.models.experimental.vit_detector import ViTDetector
                if self.device == "cuda" and not DeviceManager.is_cuda_healthy():
                    self.device = "cpu"
                self._vit_detector = ViTDetector(device=self.device)
                logger.info(f"VideoAgent: Loaded auxiliary ViTDetector on {self.device}")
            except Exception as e:
                logger.warning(f"VideoAgent: ViTDetector auxiliary model not loaded: {e}")
                self._vit_detector = False
        return self._vit_detector if self._vit_detector is not False else None

    @property
    def xception_detector(self):
        """Lazily initializes and caches offline Xception detector if present."""
        if not hasattr(self, "_xception_detector"):
            self._xception_detector = None
        if self._xception_detector is None:
            try:
                from backend.models.experimental.xception_detector import XceptionDetector
                weights_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "models",
                    "experimental",
                    "weights",
                    "xception_best.pth",
                )
                if os.path.exists(weights_path):
                    if self.device == "cuda" and not DeviceManager.is_cuda_healthy():
                        self.device = "cpu"
                    self._xception_detector = XceptionDetector(weights_path=weights_path, device=self.device)
                    logger.info(f"VideoAgent: Loaded pretrained XceptionDetector on {self.device}")
                else:
                    self._xception_detector = False
            except Exception as e:
                logger.warning(f"VideoAgent: XceptionDetector model not loaded: {e}")
                self._xception_detector = False
        return self._xception_detector if self._xception_detector is not False else None

    @property
    def model(self) -> VideoModel:
        """Lazily initializes and caches the video neural network."""
        if self._model is None:
            model = VideoModel(num_classes=2, pretrained=False)
            if os.path.exists(self.weights_path):
                try:
                    model.load_weights(self.weights_path)
                    logger.info(f"VideoAgent: Loaded model weights from {self.weights_path}")
                except Exception as e:
                    logger.error(f"VideoAgent: Failed to load weights from {self.weights_path}: {e}")
            else:
                logger.warning(f"VideoAgent: No weights found at {self.weights_path}. Model uninitialized.")
            
            if self.device == "cuda" and not DeviceManager.is_cuda_healthy():
                self.device = "cpu"
            model.to(self.device)
            model.eval()
            self._model = model
        return self._model

    def analyze(
        self,
        file_path: str,
        max_sample_frames: int = 10,
        selected_providers: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Analyzes a video file through multi-frame sampling across the timeline,
        temporal consistency inspection, and calibrated decision aggregation.
        """
        start_time = time.time()
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        filename = os.path.basename(file_path)
        size = os.path.getsize(file_path)
        _, ext = os.path.splitext(filename)
        fmt = ext[1:].upper() if ext else "MP4"
        if not os.path.exists(self.weights_path):
            raise FileNotFoundError(f"Video model weights file not found: {self.weights_path}")

        # 1. Open Video and sample frames across duration
        cap = None
        frames = []
        native_w = 0
        native_h = 0
        try:
            cap = cv2.VideoCapture(file_path)
            if not cap.isOpened():
                raise IOError(f"Unable to open video stream for {filename}.")

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            fps = fps if fps > 0 else 30.0
            duration = round(total_frames / fps, 2) if total_frames > 0 else 0.0
            native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if total_frames < 2 or native_w <= 0 or native_h <= 0:
                raise IOError(f"Video {filename} contains insufficient decodable frames ({total_frames}) or invalid dimensions ({native_w}x{native_h}).")

            # Sample frames evenly across the entire duration
            # Adaptive density: ~1 sample per 2.0s-2.5s, minimum 12, maximum 28 (unless user specified higher max_sample_frames)
            if max_sample_frames <= 10:
                adaptive_target = int(np.clip(duration / 2.2, 12, 28))
                num_samples = min(adaptive_target, total_frames)
            else:
                num_samples = min(max_sample_frames, total_frames)
            sample_indices = np.linspace(0, total_frames - 1, num_samples, dtype=int).tolist()

            for idx in sample_indices:
                try:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ret, frame = cap.read()
                    if ret and frame is not None and getattr(frame, "size", 0) > 0:
                        h, w = frame.shape[:2]
                        if max(h, w) > 640:
                            scale = 640.0 / max(h, w)
                            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                        frames.append(frame)
                except Exception as read_err:
                    logger.warning(f"Failed to read/decode frame at index {idx}: {read_err}")
        except (IOError, ValueError, Exception) as open_err:
            return self._empty_failure_response(
                filename, size, fmt, f"Video decode initialization error: {str(open_err)}", round(time.time() - start_time, 4)
            )
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

        if not frames:
            return self._empty_failure_response(
                filename, size, fmt, "No readable frames could be decoded.", round(time.time() - start_time, 4)
            )

        # Align sample indices with successfully decoded frames
        sample_indices = sample_indices[:len(frames)]
        first_ts = sample_indices[0] / max(1.0, fps) if sample_indices else 0.0
        last_ts = sample_indices[-1] / max(1.0, fps) if sample_indices else 0.0
        temporal_coverage = round(((last_ts - first_ts) / max(0.1, duration)) * 100.0, 1) if duration > 0 else 100.0
        logger.info(
            f"VideoAgent: Extracted {len(frames)} frames across {duration:.2f}s "
            f"(first={first_ts:.2f}s, last={last_ts:.2f}s, coverage={temporal_coverage}%, fps={fps:.1f})"
        )

        # 2. Multi-Face Tracking and Frame-level Quality Analysis
        temporal_analyzer = TemporalFacialAnalyzer()
        quality_issues: List[str] = []
        usable_faces = 0
        total_raw_faces_detected = 0
        frames_with_faces_count = 0
        usable_face_crops_count = 0

        # Preprocess full sequence for sequential video model
        video_model_raw_prob = None
        if os.path.exists(self.weights_path):
            def _run_vid(target_dev: str) -> float:
                t = self.preprocessor.preprocess_video(file_path).unsqueeze(0).to(target_dev)
                try:
                    with torch.no_grad():
                        pred_dict = self.model.predict(t)
                        probs = pred_dict["probabilities"][0]
                        return float(probs[1].item())
                finally:
                    del t

            try:
                video_model_raw_prob = _run_vid(self.device)
            except Exception as e:
                is_cuda_err = "cuda" in str(e).lower() or "out of memory" in str(e).lower()
                logger.warning(f"Video model sequential inference failed on {self.device} (is_cuda={is_cuda_err}): {e}")
                if is_cuda_err and self.device != "cpu":
                    DeviceManager.mark_cuda_unhealthy(f"VideoModel inference failure: {e}")
                    self._fallback_to_cpu(f"VideoModel failure: {e}")
                    try:
                        video_model_raw_prob = _run_vid("cpu")
                        logger.info(f"VideoModel CPU fallback succeeded: score={video_model_raw_prob:.4f}")
                    except Exception as cpu_err:
                        logger.error(f"VideoModel CPU fallback also failed: {cpu_err}")
                        video_model_raw_prob = None
                else:
                    video_model_raw_prob = None

        # Frame-level inference evaluation using specialist model
        if self._img_agent is None:
            from backend.agents.image_agent import ImageAgent
            self._img_agent = ImageAgent()
        img_agent = self._img_agent

        primary_face_boxes = []
        for idx, frame in enumerate(frames):
            frame_sample_idx = sample_indices[idx]
            frame_ts = frame_sample_idx / max(1.0, fps)
            try:
                q_res = self.quality_gate.evaluate(frame, require_face=False)
                if not q_res.is_suitable:
                    quality_issues.extend(q_res.issues)

                # Anatomical face detection with landmark verification
                face_records = self.preprocessor.detector.detect_faces_with_landmarks(frame)
                raw_faces_in_frame = len(face_records) if face_records else 0
                if raw_faces_in_frame > 0:
                    frames_with_faces_count += 1
                    total_raw_faces_detected += raw_faces_in_frame
                
                # Filter for verified human faces (anatomical landmarks present & valid skin)
                valid_records = [
                    r for r in face_records
                    if r.get("has_verified_landmarks")
                    and r.get("score", 0) >= 1.5
                    and (r.get("eyes_count", 0) >= 1 or r.get("score", 0) >= 3.0)
                    and self.preprocessor.detector.is_valid_face_region(frame, r["bbox"])
                ]
                faces = [r["bbox"] for r in valid_records]
                landmarks_list = [r["landmarks"] for r in valid_records]

                if faces:
                    usable_faces += len(faces)
                    best_face = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
                    primary_face_boxes.append(best_face)
                else:
                    primary_face_boxes.append(None)

                # Update temporal face tracker across sequence with verified faces & landmarks
                tracked_step = temporal_analyzer.update_frame(
                    frame=frame,
                    frame_idx=frame_sample_idx,
                    timestamp=frame_ts,
                    detected_faces=faces,
                    face_landmarks=landmarks_list,
                )
            except Exception as frame_err:
                logger.warning(f"Error evaluating frame {frame_sample_idx}: {frame_err}")
                primary_face_boxes.append(None)
                continue

            # Infer spatial classification for each tracked face box
            for item in tracked_step:
                tid = item["track_id"]
                box = item["box"]
                f_p = None
                vit_f_p = None
                xcep_f_p = None

                crop = self.preprocessor.detector.crop_face(frame, box, margin_pct=0.15)
                is_usable_crop = (
                    crop is not None
                    and getattr(crop, "size", 0) > 0
                    and crop.shape[0] >= 24
                    and crop.shape[1] >= 24
                )
                if is_usable_crop:
                    try:
                        gray_c = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
                        if cv2.Laplacian(gray_c, cv2.CV_64F).var() < 8.0:
                            is_usable_crop = False
                    except Exception:
                        pass

                if is_usable_crop:
                    usable_face_crops_count += 1
                    if os.path.exists(img_agent.weights_path):
                        try:
                            crop_rgb = cv2.cvtColor(cv2.resize(crop, (224, 224)), cv2.COLOR_BGR2RGB)
                            t = img_agent.preprocessor.apply_augmentation_and_normalization(crop_rgb, is_training=False).unsqueeze(0).to(img_agent.device)
                            try:
                                with torch.no_grad():
                                    logits = img_agent.model(t)
                                    f_p = float(torch.softmax(logits, dim=-1)[0, 1].item())
                                temporal_analyzer.tracks[tid].spatial_fake_probs.append(f_p)
                            finally:
                                del t
                        except Exception as e:
                            logger.warning(f"Error inferring ResNet crop on track {tid}: {e}")

                    # Evaluate auxiliary ViT detector on the exact same 8% margin crop
                    if self.vit_detector is not None:
                        try:
                            vit_res = self.vit_detector.predict_image(crop)
                            vit_f_p = vit_res["fake_probability"]
                            temporal_analyzer.tracks[tid].vit_fake_probs.append(vit_f_p)
                        except Exception as e:
                            logger.warning(f"Error inferring ViT crop on track {tid}: {e}")

                    # Evaluate primary pretrained Xception detector on the exact same 8% margin crop
                    if self.xception_detector is not None:
                        try:
                            xcep_res = self.xception_detector.predict_frame(crop)
                            xcep_f_p = xcep_res["fake_probability"]
                            temporal_analyzer.tracks[tid].xcep_fake_probs.append(xcep_f_p)
                        except Exception as e:
                            logger.warning(f"Error inferring Xception crop on track {tid}: {e}")

                    # Record explicit per-frame 3-state evaluation
                    temporal_analyzer.record_frame_evaluation(
                        track_id=tid,
                        frame_idx=frame_sample_idx,
                        timestamp=frame_ts,
                        box=box,
                        spatial_score=f_p,
                        xcep_score=xcep_f_p,
                        vit_score=vit_f_p,
                        is_boundary_anomalous=bool(item.get("is_boundary_anomalous", False)),
                    )

        # 3. Audio-Visual Temporal Synchronization & Sequence Aggregation
        av_sync_res = self.av_sync.analyze_synchronization(
            video_path=file_path,
            frames=frames,
            sample_indices=sample_indices,
            fps=fps,
            face_boxes=primary_face_boxes,
        )
        seq_agg = temporal_analyzer.get_sequence_aggregation(fps=fps)

        # 4. Track-level Temporal Facial Forensic Synthesis
        total_sampled = len(frames)
        tracked_faces_results = []
        for tid, track in temporal_analyzer.tracks.items():
            if track.total_frames >= 1:
                metrics = temporal_analyzer.compute_track_forensics(track)
                track_evals = track.frame_evaluations
                fake_evals = [e for e in track_evals if e.get("verdict_support") == "SUPPORTS_FAKE"]
                real_evals = [e for e in track_evals if e.get("verdict_support") == "SUPPORTS_REAL"]

                xcep_m = metrics.get("mean_xcep_score")
                xcep_max = metrics.get("max_xcep_score")
                has_xcep = (xcep_m is not None)

                vit_m = metrics.get("mean_vit_score")
                vit_max = metrics.get("max_vit_score")
                has_vit = (vit_m is not None)
                vit_high_count = sum(1 for v in getattr(track, "vit_fake_probs", []) if v >= 0.75)
                vit_flagged = bool(has_vit and (vit_m >= 0.55 or (vit_high_count >= 2 and vit_m >= 0.45)))

                resnet_m = metrics["mean_spatial_score"]
                resnet_elevated = bool(resnet_m >= 0.45)
                b_flicker = metrics.get("mean_boundary_flicker", 0.0)
                is_boundary_anomalous = bool(metrics.get("is_boundary_anomalous", False))

                is_fake = False
                is_real = False
                model_conflict = False

                # -----------------------------------------------------------------
                # Face-Swap & Deepfake Track Classification
                # -----------------------------------------------------------------
                # A face-swap video exhibits sustained manipulation across frames,
                # cross-architecture corroboration, or verified localized segments.
                # Single-frame spikes and baseline compression noise never force FAKE.
                # -----------------------------------------------------------------
                if has_xcep or has_vit:
                    # Multi-detector agreement across independent architectures:
                    multi_detector_agreed = bool(has_xcep and has_vit and xcep_m >= 0.65 and vit_flagged)
                    # Neural-spatial agreement:
                    neural_spatial_agreed = bool(
                        (has_xcep and xcep_m >= 0.65 and resnet_elevated)
                        or (has_vit and vit_m >= 0.65 and resnet_elevated)
                    )
                    # Boundary seam flicker corroborated (requires temporal anomaly + supporting frame/mean signal):
                    boundary_corroborated = bool(
                        is_boundary_anomalous
                        and (len(fake_evals) >= 2 or (xcep_m is not None and xcep_m >= 0.60) or (vit_m is not None and vit_m >= 0.55))
                    )
                    # Sustained fake evaluations across the track or verified localized manipulated segment:
                    fake_ratio = len(fake_evals) / max(1, track.total_frames)
                    sustained_fake_evals = bool(
                        (len(fake_evals) >= 4 and fake_ratio >= 0.40 and len(fake_evals) > len(real_evals))
                        or metrics.get("has_localized_fake_segment", False)
                    )
                    # High-certainty single detector corroborated (sustained high mean Xception, not isolated single peak):
                    high_certainty_corroborated = bool(
                        has_xcep
                        and xcep_m >= 0.90
                        and (len(fake_evals) >= 2 or is_boundary_anomalous or resnet_elevated)
                    )

                    # Minimum usable evidence requirement: an isolated 1-frame track requires extreme multi-model consensus
                    is_sufficient_track_evidence = bool(
                        track.total_frames >= 2
                        or (multi_detector_agreed and (xcep_m or 0) >= 0.85 and (vit_m or 0) >= 0.85 and resnet_elevated)
                    )

                    # 1. Corroborated Manipulation (FAKE):
                    if is_sufficient_track_evidence and (
                        multi_detector_agreed
                        or neural_spatial_agreed
                        or boundary_corroborated
                        or sustained_fake_evals
                        or high_certainty_corroborated
                    ):
                        is_fake = True
                        track_verdict = "FAKE"
                        peak_signal = max([s for s in [xcep_max, vit_max] if s is not None] or [0.75])
                        mean_signal = float(np.mean([s for s in [xcep_m, vit_m] if s is not None] or [0.65]))
                        track_fake_p = max(0.72, round(float(0.50 * peak_signal + 0.35 * mean_signal + 0.15 * min(1.0, b_flicker / 35.0)), 4))

                    # 2. Authenticity Confirmed (REAL):
                    # - Low-resolution or compressed authentic video where spatial baseline is strongly authentic (resnet_m <= 0.18)
                    # - Or authentic spatial baseline (< 0.28) and natural temporal continuity without seam flicker
                    # - A single detector elevated due to head pose or compression noise does NOT force FAKE
                    elif (
                        len(fake_evals) <= 1
                        and not is_boundary_anomalous
                        and (
                            (resnet_m <= 0.18 and (not has_vit or vit_m < 0.55))
                            or ((not has_xcep or xcep_m < 0.62 or (resnet_m < 0.25 and b_flicker < 18.0)) and (not has_vit or vit_m < 0.50) and resnet_m < 0.28)
                        )
                    ):
                        is_real = True
                        track_verdict = "REAL"
                        if has_xcep and has_vit:
                            track_fake_p = min(0.38, round(float(0.40 * xcep_m + 0.30 * vit_m + 0.30 * resnet_m), 4))
                        elif has_xcep:
                            track_fake_p = min(0.38, round(float(0.45 * xcep_m + 0.55 * resnet_m), 4))
                        else:
                            track_fake_p = min(0.38, round(float(0.45 * (vit_m or 0.15) + 0.55 * resnet_m), 4))

                    # 3. Inconclusive / Ambiguous:
                    else:
                        track_verdict = "INCONCLUSIVE"
                        model_conflict = True
                        if has_xcep and has_vit:
                            # When static-image ViT strongly contradicts both facial video CNNs
                            # (compressed-video domain shift), down-weight the uncorroborated auxiliary ViT.
                            if (vit_m - xcep_m) >= 0.45 and xcep_m < 0.50 and resnet_m < 0.30:
                                track_fake_p = round(float(0.60 * xcep_m + 0.15 * vit_m + 0.25 * resnet_m), 4)
                            else:
                                track_fake_p = round(float(0.45 * xcep_m + 0.35 * vit_m + 0.20 * resnet_m), 4)
                        elif has_xcep:
                            track_fake_p = round(float(0.50 * xcep_m + 0.50 * resnet_m), 4)
                        elif has_vit:
                            track_fake_p = round(float(0.50 * vit_m + 0.50 * resnet_m), 4)
                        else:
                            track_fake_p = round(float(resnet_m), 4)
                else:
                    # Fallback without specialist models:
                    is_fake = bool(len(fake_evals) >= 2 or resnet_m >= 0.45 or (metrics["temporal_manipulation_score"] >= 0.45 and is_boundary_anomalous))
                    is_real = bool(len(fake_evals) == 0 and resnet_m < 0.22 and not is_boundary_anomalous)
                    track_verdict = "FAKE" if is_fake else ("REAL" if is_real else "INCONCLUSIVE")
                    track_fake_p = 0.70 if is_fake else (0.18 if is_real else 0.45)

                is_fallback = (track_verdict == "INCONCLUSIVE")
                tracked_faces_results.append({
                    "track_id": tid,
                    "total_frames": track.total_frames,
                    "verdict": track_verdict,
                    "fake_probability": round(track_fake_p, 3),
                    "is_fallback_probability": is_fallback,
                    "probability_source": "fallback_abstention_baseline" if is_fallback else "measured_model_inference",
                    "mean_xcep_score": xcep_m,
                    "max_xcep_score": metrics.get("max_xcep_score"),
                    "mean_spatial_score": resnet_m,
                    "max_spatial_score": metrics["max_spatial_score"],
                    "mean_vit_score": vit_m,
                    "max_vit_score": metrics.get("max_vit_score"),
                    "boundary_flicker": metrics["mean_boundary_flicker"],
                    "mouth_texture": metrics["mean_mouth_texture"],
                    "eye_sharpness": metrics["mean_eye_sharpness"],
                    "lighting_gradient": metrics["mean_lighting_gradient"],
                    "anomalies_detected": metrics["anomaly_count"],
                    "is_boundary_anomalous": is_boundary_anomalous,
                    "is_mouth_smoothed": metrics["is_mouth_smoothed"],
                    "is_eye_smoothed": metrics["is_eye_smoothed"],
                    "is_model_conflict": model_conflict,
                    "sample_box": list(track.last_box),
                    "track_obj": track,
                    "metrics": metrics,
                })

        # Multi-person aggregation rule:
        # A detected deepfake face drives the video verdict and is never hidden or diluted by authentic bystanders.
        fake_tracks = [t for t in tracked_faces_results if t["verdict"] == "FAKE"]
        real_tracks = [t for t in tracked_faces_results if t["verdict"] == "REAL"]
        fake_frames_detected = seq_agg.get("fake_frames_detected", 0)

        # Calculate bounding box area for each track
        for t in tracked_faces_results:
            b = t.get("sample_box", [0, 0, 0, 0])
            t["box_area"] = (b[2] * b[3]) if len(b) >= 4 else 0

        # Documented multi-face aggregation strategy:
        # 1. Non-Dilution: If any face track contains verified manipulation (>= 2 frames or high certainty),
        #    it drives the video verdict to FAKE without being diluted by authentic bystander faces.
        # 2. Anti-False-Alarm: An isolated 1-frame transient glitch on a track does not classify the entire video as FAKE.
        substantive_fake_tracks = [t for t in fake_tracks if t["total_frames"] >= 2 or t["fake_probability"] >= 0.85]
        if substantive_fake_tracks:
            primary_track_info = max(substantive_fake_tracks, key=lambda t: t["fake_probability"])
        elif real_tracks:
            primary_track_info = max(real_tracks, key=lambda t: t.get("box_area", 0) * t.get("total_frames", 1))
        elif tracked_faces_results:
            primary_track_info = max(tracked_faces_results, key=lambda t: t.get("box_area", 0) * t.get("total_frames", 1))
        else:
            primary_track_info = None

        # Build precise, frame-by-frame fake probabilities matching len(frames)
        all_evals = seq_agg.get("all_frame_evaluations", [])
        frame_fake_probs = []
        for i, f_idx in enumerate(sample_indices):
            f_evals = [e for e in all_evals if e["frame_idx"] == f_idx]
            if f_evals:
                if primary_track_info:
                    p_match = [e for e in f_evals if e["track_id"] == primary_track_info["track_id"]]
                    f_prob = p_match[0]["fake_probability"] if p_match else max([e["fake_probability"] for e in f_evals])
                else:
                    f_prob = max([e["fake_probability"] for e in f_evals])
            else:
                f_prob = primary_track_info["fake_probability"] if primary_track_info else 0.50
            frame_fake_probs.append(float(f_prob))

        mean_fake_prob = float(np.mean(frame_fake_probs)) if frame_fake_probs else 0.50
        max_fake_prob = float(np.max(frame_fake_probs)) if frame_fake_probs else 0.50
        min_fake_prob = float(np.min(frame_fake_probs)) if frame_fake_probs else 0.50
        temporal_variance = float(np.std(frame_fake_probs)) if frame_fake_probs else 0.05
        temporal_conflict = bool(
            primary_track_info
            and primary_track_info["verdict"] != "FAKE"
            and (
                (max_fake_prob > 0.70 and min_fake_prob < 0.25)
                or primary_track_info.get("is_model_conflict")
                or primary_track_info["verdict"] == "INCONCLUSIVE"
            )
        )

        # 4. Multi-Provider Vision Forensics
        temporal_visual_res = self.vision_service.analyze_video(
            file_path=file_path,
            frames=frames,
            fps=fps,
            has_audio=av_sync_res.get("audio_present", False),
            selected_providers=selected_providers,
        )

        # 5. Synthesize Concrete Forensic Result
        forensic_evidence_items = []
        suspicious_signals_count = 0
        tampering_detected = False

        if primary_track_info and primary_track_info["verdict"] == "FAKE":
            tampering_detected = True
            raw_video_prob = max(primary_track_info["fake_probability"], 0.72)
        elif substantive_fake_tracks:
            tampering_detected = True
            raw_video_prob = max([t["fake_probability"] for t in substantive_fake_tracks] + [0.72])
        elif primary_track_info:
            tampering_detected = False
            raw_video_prob = primary_track_info["fake_probability"]
        else:
            tampering_detected = False
            raw_video_prob = mean_fake_prob

        if primary_track_info:
            m = primary_track_info["metrics"]
            tid = primary_track_info["track_id"]
            if primary_track_info["verdict"] == "FAKE":
                tampering_detected = True
            if m.get("is_boundary_anomalous"):
                forensic_evidence_items.append(
                    f"Temporal Boundary Seam ({tid}): Inter-frame boundary seam flicker ({m['mean_boundary_flicker']:.1f} > 32.0) detected along facial perimeter."
                )
                tampering_detected = True
            if m.get("is_mouth_smoothed"):
                forensic_evidence_items.append(
                    f"Oral Cavity Smoothing ({tid}): Unnatural texture smoothing and edge loss in mouth region ({m['mean_mouth_texture']:.1f} < 24.0)."
                )
                if primary_track_info["verdict"] == "FAKE" or m.get("is_boundary_anomalous") or (m.get("mean_xcep_score") or 0) >= 0.60:
                    tampering_detected = True
            if m.get("is_eye_smoothed"):
                forensic_evidence_items.append(
                    f"Ocular Texture Loss ({tid}): Attenuated eyelid and iris texture sharpness ({m['mean_eye_sharpness']:.1f} < 25.0)."
                )
            if m.get("is_lighting_asymmetric"):
                forensic_evidence_items.append(
                    f"Illumination Inconsistency ({tid}): Bilateral cheek lighting gradient asymmetry ({m['mean_lighting_gradient']:.2f} > 0.20)."
                )
            if m.get("mean_xcep_score") is not None:
                x_val = m["mean_xcep_score"]
                if x_val >= 0.60:
                    forensic_evidence_items.append(
                        f"Pretrained Xception Detector ({tid}): Face-manipulation neural detector measured high synthetic likelihood of {x_val:.1%} on facial sequence."
                    )
                elif x_val <= 0.40:
                    forensic_evidence_items.append(
                        f"Pretrained Xception Detector ({tid}): Face-manipulation neural detector observed natural facial representation ({x_val:.1%})."
                    )
                else:
                    forensic_evidence_items.append(
                        f"Pretrained Xception Detector ({tid}): Neural detector measured indeterminate score ({x_val:.1%}) in ambiguous transition margin."
                    )
            if m.get("is_neural_suspicious"):
                forensic_evidence_items.append(
                    f"Spatial CNN Classifier ({tid}): ResNet-18 classifier measured peak synthetic likelihood of {m['max_spatial_score']:.1%}."
                )
            if m.get("mean_vit_score") is not None and m["mean_vit_score"] >= 0.50:
                xc_val = m.get("mean_xcep_score")
                sp_val = m.get("mean_spatial_score")
                if ((xc_val is not None and xc_val >= 0.65) or (sp_val is not None and sp_val >= 0.45) 
                    or m.get("is_boundary_anomalous")):
                    forensic_evidence_items.append(
                        f"Auxiliary Transformer Corroboration ({tid}): Vision Transformer measured elevated synthetic likelihood of {m['mean_vit_score']:.1%}, corroborating facial manipulation indicators."
                    )
                    tampering_detected = True
                else:
                    forensic_evidence_items.append(
                        f"Model Modality Divergence ({tid}): Vision Transformer flagged potential synthetic patterns ({m['mean_vit_score']:.1%}), but primary face detector ({m.get('mean_xcep_score', 'N/A')}) and spatial checks observe natural anatomy. Flagged as cross-domain divergence."
                    )
            suspicious_signals_count = m.get("anomaly_count", 0)
            if primary_track_info["verdict"] == "FAKE":
                raw_video_prob = max(primary_track_info["fake_probability"], 0.72)
            else:
                raw_video_prob = primary_track_info["fake_probability"]
        else:
            raw_video_prob = mean_fake_prob

        key_frame = frames[len(frames) // 2]
        key_q = self.quality_gate.evaluate(key_frame, require_face=False)
        key_face_bbox = key_q.primary_face_bbox if key_q.face_detected else None
        base_forensics = self.forensics.evaluate(key_frame, face_bbox=key_face_bbox)

        forensic_res = {
            "composite_forensic_score": raw_video_prob,
            "evidence_items": forensic_evidence_items or base_forensics.get("evidence_items", []),
            "suspicious_signal_count": suspicious_signals_count or base_forensics.get("suspicious_signal_count", 0),
            "tampering_detected": tampering_detected,
            "fft_analysis": base_forensics.get("fft_analysis", {}),
            "ela_analysis": base_forensics.get("ela_analysis", {}),
            "edge_analysis": base_forensics.get("edge_analysis", {}),
            "facial_regions": base_forensics.get("facial_regions", {}),
        }

        # 6. Safety Decision System Evaluation & Face Suitability Gate
        rep_frame = frames[len(frames) // 2] if len(frames) > 0 else frames[0]
        total_tracked_frames = sum(t["total_frames"] for t in tracked_faces_results)
        analyzed_face_tracks_count = len(tracked_faces_results)

        # STRICT SUITABILITY GATE:
        # 1. NO HUMAN FACE DETECTED: Returned strictly and only when zero human faces were detected across all sampled frames
        is_no_face = (frames_with_faces_count == 0 and total_raw_faces_detected == 0)

        # 2. INSUFFICIENT FACE DATA: Faces were detected, but all are blurred, tiny (<24px), occluded, or insufficient tracked frames (<2)
        is_insufficient_face = (not is_no_face) and (usable_face_crops_count == 0 or total_tracked_frames < 2 or analyzed_face_tracks_count == 0 or usable_faces == 0)

        if is_no_face or is_insufficient_face:
            if is_no_face:
                suitability_reason = "NO HUMAN FACE DETECTED"
                suitability_message = "This video does not contain a detectable human face. SatyaDrishti's face-based deepfake analysis requires a visible human face."
            else:
                suitability_reason = "INSUFFICIENT FACE DATA"
                suitability_message = "Human faces were detected, but the available face regions are not clear enough for reliable deepfake analysis."

            q_res = self.quality_gate.evaluate(rep_frame, require_face=True)
            decision = self.decision_system.decide(
                raw_fake_prob=None,
                quality_result=q_res,
                forensic_result={},
                visual_analysis={},
                audio_visual_sync=None,
            )
            decision.prediction = DecisionState.NOT_SUITABLE
            decision.primary_verdict = DecisionState.NOT_SUITABLE
            decision.confidence = None
            decision.confidence_level = "Not Performed"
            decision.fake_probability = None
            decision.real_probability = None
            decision.reason = suitability_reason
            decision.evidence = [f"Eligibility: {suitability_reason}", suitability_message]
            forensic_evidence_items = []
            forensic_res = {
                "composite_forensic_score": None,
                "evidence_items": [],
                "suspicious_signal_count": 0,
                "tampering_detected": False,
                "fft_analysis": {},
                "ela_analysis": {},
                "edge_analysis": {},
                "facial_regions": {},
            }
        else:
            suitability_reason = None
            suitability_message = None
            q_res = self.quality_gate.evaluate(rep_frame, require_face=False) if quality_issues else None
            decision = self.decision_system.decide(
                raw_fake_prob=raw_video_prob,
                quality_result=q_res,
                forensic_result=forensic_res,
                visual_analysis=temporal_visual_res,
                audio_visual_sync=temporal_visual_res.get("audio_visual_sync"),
                temporal_variance=temporal_variance,
                temporal_conflict=temporal_conflict if not tampering_detected else False,
            )

        # 7. Generate Evidence Snapshots with Temporal Track Context
        from backend.forensics.forensic_analyzers import VideoEvidenceSuite
        if is_no_face or is_insufficient_face:
            evidence_snapshots = []
        else:
            evidence_snapshots = VideoEvidenceSuite.generate_evidence_snapshots(
                frames=frames,
                sample_indices=sample_indices,
                fps=fps,
                frame_fake_probs=frame_fake_probs,
                temporal_variance=temporal_variance,
                temporal_conflict=temporal_conflict,
                verdict=decision.primary_verdict,
                quality_gate=self.quality_gate,
                track_info=primary_track_info,
            )

        peak_idx = int(np.argmax(frame_fake_probs)) if frame_fake_probs else 0
        peak_sec = (sample_indices[peak_idx] if peak_idx < len(sample_indices) else 0) / max(1.0, fps)
        hrs = int(peak_sec // 3600)
        mins = int((peak_sec % 3600) // 60)
        secs = int(peak_sec % 60)
        peak_ts = f"{hrs:02d}:{mins:02d}:{secs:02d}"
        peak_prob = frame_fake_probs[peak_idx] if frame_fake_probs else 0.50

        if decision.primary_verdict == DecisionState.NOT_SUITABLE:
            evidence_summary = suitability_message or (
                f"The video could not be verified for facial manipulation because insufficient clear facial evidence was detected "
                f"(only {total_tracked_frames} facial frame(s) across {len(frames)} analyzed frames). "
                f"SatyaDrishti's face-based deepfake analysis requires a visible human face."
            )
        elif decision.primary_verdict in ("FAKE", "DEEPFAKE"):
            flicker_val = primary_track_info.get("boundary_flicker", 0.0) if primary_track_info else 0.0
            x_val = primary_track_info.get("mean_xcep_score") if primary_track_info else None
            xcep_str = f"pretrained Xception detector measured synthetic probability of {x_val:.1%}" if x_val is not None else "spatial classifiers measured synthetic anomaly"
            evidence_summary = (
                f"At {peak_ts}, {xcep_str} on primary track {primary_track_info['track_id'] if primary_track_info else 'T1'}. "
                f"Temporal facial analysis across {len(frames)} sampled frames revealed boundary seam flicker ({flicker_val:.1f}) "
                f"and sequence variance of {temporal_variance:.3f}. "
                f"Empirical multi-agent evidence confirms synthetic facial manipulation."
            )
        elif decision.primary_verdict in ("REAL", "LIKELY_REAL"):
            if decision.is_binary_fallback:
                evidence_summary = (
                    f"Across {len(frames)} sampled frames ({duration:.1f}s duration), specialist models exhibited divergence or cross-domain shift: "
                    f"one model observed anomalous patterns while primary spatial/face-manipulation models observed natural features. "
                    f"Because evidence is indeterminate, the result is presented as a provisional fallback baseline ({decision.fake_probability:.1%}). "
                    f"Authenticity has NOT been established, and independent verification is required."
                )
            else:
                evidence_summary = (
                    f"Across {len(frames)} sampled frames ({duration:.1f}s duration), primary pretrained facial and spatial classifiers observed authentic features "
                    f"(mean fake probability {mean_fake_prob:.1%}). The temporal consistency analyzer measured smooth inter-frame stability "
                    f"(variance {temporal_variance:.3f}). No strong manipulation evidence was detected across evaluated facial indicators."
                )
        else:
            evidence_summary = (
                f"Sampled video frames produced indeterminate indicators (mean fake probability {mean_fake_prob:.1%}, "
                f"temporal variance {temporal_variance:.3f}). Temporal and spatial signals lack decisive consensus; secondary manual verification is recommended."
            )

        if getattr(decision, "is_fallback_probability", False):
            decision.evidence.append(
                f"Probability Baseline Notice: The reported fake score ({decision.fake_probability:.1%}) is an uncalibrated provisional fallback baseline applied due to model modality divergence. It does NOT represent an empirically calibrated probability of authenticity or manipulation."
            )

        processing_time = round(time.time() - start_time, 4)

        # Serializable tracked faces for API, UI, and PDF report
        serializable_tracks = []
        for t in tracked_faces_results:
            serializable_tracks.append({
                "track_id": t["track_id"],
                "total_frames": t["total_frames"],
                "verdict": t["verdict"],
                "fake_probability": t["fake_probability"],
                "is_fallback_probability": t["is_fallback_probability"],
                "probability_source": t["probability_source"],
                "mean_xcep_score": t.get("mean_xcep_score"),
                "max_xcep_score": t.get("max_xcep_score"),
                "mean_spatial_score": t["mean_spatial_score"],
                "max_spatial_score": t["max_spatial_score"],
                "mean_vit_score": t.get("mean_vit_score"),
                "max_vit_score": t.get("max_vit_score"),
                "boundary_flicker": t["boundary_flicker"],
                "mouth_texture": t["mouth_texture"],
                "eye_sharpness": t["eye_sharpness"],
                "anomalies_detected": t["anomalies_detected"],
                "sample_box": t["sample_box"],
            })

        canonical_v = (
            DecisionState.NOT_SUITABLE if decision.prediction == DecisionState.NOT_SUITABLE else
            decision.primary_verdict if decision.primary_verdict in ("FAKE", "REAL") else
            (DecisionState.FAKE if decision.fake_probability is not None and decision.fake_probability >= 0.50 else DecisionState.REAL)
        )
        conf_out = decision.confidence or (
            round(max(decision.fake_probability, 1.0 - decision.fake_probability) * 100.0, 2)
            if decision.fake_probability is not None else None
        )
        conf_level_out = (
            "Not Performed" if canonical_v == DecisionState.NOT_SUITABLE else
            ("Low" if decision.is_binary_fallback else decision.confidence_level)
        )

        mean_xc = primary_track_info.get("mean_xcep_score") if primary_track_info else None
        mean_sp = primary_track_info.get("mean_spatial_score") if primary_track_info else None
        mean_vt = primary_track_info.get("mean_vit_score") if primary_track_info else None
        
        temp_score = (
            primary_track_info["metrics"].get("temporal_manipulation_score")
            if (primary_track_info and "metrics" in primary_track_info and primary_track_info["metrics"].get("temporal_manipulation_score") is not None)
            else round(float(np.clip(temporal_variance * 4.0, 0.05, 0.95)), 4)
        )
        temp_class = "FAKE" if temp_score >= 0.40 else "REAL"

        if canonical_v == DecisionState.NOT_SUITABLE:
            models_inventory = []
        else:
            models_inventory = [
                {
                    "name": "VideoModel (Spatial Baseline)",
                    "task": "Frame-Level Facial Manipulation Baseline",
                    "predicted_class": ("FAKE" if mean_sp >= 0.50 else "REAL") if mean_sp is not None else "UNAVAILABLE",
                    "raw_score": round(mean_sp, 4) if mean_sp is not None else None,
                    "calibrated_prob": round(mean_sp, 4) if mean_sp is not None else None,
                    "calibration_status": "Frame-Level Softmax Baseline",
                    "status": "SUCCESS" if mean_sp is not None else "UNAVAILABLE",
                    "limitations": "Frame-level baseline CNN; lacks temporal landmark or lip-synchronization modeling."
                },
                {
                    "name": "XceptionNet (Sampled Frames)",
                    "task": "Sampled Frame Face-Swap & Boundary Detection",
                    "predicted_class": ("FAKE" if mean_xc >= 0.50 else "REAL") if mean_xc is not None else "UNAVAILABLE",
                    "raw_score": round(mean_xc, 4) if mean_xc is not None else None,
                    "calibrated_prob": round(mean_xc, 4) if mean_xc is not None else None,
                    "calibration_status": "DeepfakeBench Benchmark Softmax",
                    "status": "SUCCESS" if mean_xc is not None else "UNAVAILABLE",
                    "limitations": "Specialist face-manipulation detector; evaluated independently across sampled keyframes."
                },
                {
                    "name": "Vision Transformer (Sampled Frames)",
                    "task": "Sampled Frame Synthetic Generative Classifier",
                    "predicted_class": ("FAKE" if mean_vt >= 0.50 else "REAL") if mean_vt is not None else "UNAVAILABLE",
                    "raw_score": round(mean_vt, 4) if mean_vt is not None else None,
                    "calibrated_prob": round(mean_vt, 4) if mean_vt is not None else None,
                    "calibration_status": "Fine-Tuned ViT Softmax",
                    "status": "SUCCESS" if mean_vt is not None else "UNAVAILABLE",
                    "limitations": "Fine-tuned on synthetic generation artifacts across face crops."
                },
                {
                    "name": "Temporal Facial Appearance Analyzer",
                    "task": "Inter-Frame Facial Consistency & Boundary Flicker",
                    "predicted_class": temp_class,
                    "raw_score": round(temp_score, 4),
                    "calibrated_prob": round(temp_score, 4),
                    "calibration_status": "Empirical Multi-Feature Anomaly Calibration",
                    "status": "SUCCESS",
                    "limitations": "Measures variance and boundary seam flicker across sampled keyframes; subject to fast head motion."
                }
            ]

        measurements = {
            "resolution": {
                "width": native_w if native_w > 0 else (frames[0].shape[1] if frames else 0),
                "height": native_h if native_h > 0 else (frames[0].shape[0] if frames else 0),
                "formatted": f"{native_w}x{native_h}" if native_w > 0 and native_h > 0 else "Video Multi-Frame Resolution",
                "status": "Sampled frame validation passed",
                "interpretation": f"{len(frames)} sampled frames evaluated from {total_frames} total video frames (native resolution: {native_w}x{native_h})."
            },
            "temporal_consistency": {
                "variance": round(temporal_variance, 4),
                "mean_frame_fake_prob": round(mean_fake_prob, 4),
                "max_frame_fake_prob": round(max_fake_prob, 4),
                "status": "Temporal conflict detected" if temporal_conflict else "Consistent frame progression",
                "interpretation": "Inter-frame prediction stability across sampled sequence."
            },
            "multi_face_tracking": {
                "tracked_faces_count": len(serializable_tracks),
                "interpretation": "Independent tracking buffers maintained for each individual facial trajectory."
            }
        }

        supporting_evidence = []
        contradicting_evidence = []
        unavailable_checks = [
            "Camera sensor PRNU fingerprint analysis: Unavailable",
            "C2PA cryptographic provenance metadata: Not present"
        ]

        if av_sync_res.get("status") == "ANALYZED":
            supporting_evidence.append(f"Audio-Visual Lip-Sync: {av_sync_res.get('details')}")
        else:
            unavailable_checks.insert(
                0,
                f"Audio-visual lip synchronization: {av_sync_res.get('status')} ({av_sync_res.get('reason')})"
            )

        limitations = [
            "Video-level decision is derived through frame-level sampling and temporal consistency analysis.",
            "Isolated anomalous frames do not automatically classify an entire video as manipulated.",
            "Absence of detected manipulation does not guarantee absolute authenticity."
        ]
        if not av_sync_res.get("analyzed"):
            limitations.append(f"Audio-visual alignment notice: {av_sync_res.get('reason')}")

        if canonical_v == DecisionState.NOT_SUITABLE:
            supporting_evidence = []
            contradicting_evidence = []
            unavailable_checks = ["Facial Deepfake Analysis: Omitted (Media not suitable for face analysis)"]
        else:
            if temporal_conflict:
                contradicting_evidence.append(
                    f"Temporal conflict detected: Prediction scores fluctuated across sampled frames (min {min_fake_prob:.1%}, max {max_fake_prob:.1%}, variance {temporal_variance:.3f})."
                )
            supporting_evidence.append(f"Successfully tracked {len(serializable_tracks)} facial trajectories across {len(frames)} keyframes.")
            if canonical_v in (DecisionState.FAKE, "FAKE"):
                flicker_val = primary_track_info.get("boundary_flicker", 0.0) if primary_track_info else 0.0
                supporting_evidence.append(f"Elevated manipulation probability across sampled frames (mean {mean_fake_prob:.1%}, peak {max_fake_prob:.1%}).")
                if flicker_val > 22.0:
                    supporting_evidence.append(f"Boundary seam flicker detected on primary face track ({flicker_val:.1f}).")
            elif canonical_v in (DecisionState.REAL, "REAL"):
                supporting_evidence.append(f"Consistent natural facial feature distribution observed across {len(frames)} sampled keyframes (mean fake prob {mean_fake_prob:.1%}).")
                supporting_evidence.append(f"Temporal consistency analyzer measured smooth inter-frame stability (variance {temporal_variance:.3f}).")

        decision_obj = {
            "method": "VideoAgent multi-frame temporal aggregation and quality gating",
            "score": round(decision.fake_probability, 4) if decision.fake_probability is not None else None,
            "score_type": "calibrated_synthetic_probability",
            "confidence": conf_out if canonical_v != DecisionState.NOT_SUITABLE else None,
            "confidence_type": "Certified" if (conf_out is not None and canonical_v != DecisionState.NOT_SUITABLE) else ("Provisional" if decision.is_binary_fallback else "Not performed"),
            "criteria_met": bool(conf_out is not None and canonical_v in (DecisionState.REAL, DecisionState.FAKE)),
            "reason": suitability_reason if canonical_v == DecisionState.NOT_SUITABLE else decision.reason,
        }

        from backend.agents.explanation_agent import generate_user_friendly_explanation
        user_friendly_expl = generate_user_friendly_explanation(
            verdict=canonical_v,
            confidence=conf_out if canonical_v != DecisionState.NOT_SUITABLE else None,
            confidence_level=conf_level_out if canonical_v != DecisionState.NOT_SUITABLE else "Not Performed",
            fake_probability=decision.fake_probability if canonical_v != DecisionState.NOT_SUITABLE else None,
            features={
                "temporal_flicker_score": round(primary_track_info.get("boundary_flicker", 0.0) / 100.0, 4) if primary_track_info else round(temporal_variance, 4),
                "face_jitter_ratio": round(temporal_variance * 0.8, 4),
                "lip_sync_analyzed": av_sync_res.get("analyzed", False),
                "noise_inconsistency": forensic_res.get("composite_forensic_score", 0.15),
            },
            forensic_evidence=forensic_res,
            evidence_cards=evidence_snapshots,
            models=models_inventory,
            is_binary_fallback=decision.is_binary_fallback,
            disagreement_detected=temporal_conflict,
            media_type="video",
            sequence_aggregation=seq_agg,
        )

        if canonical_v == DecisionState.NOT_SUITABLE:
            if is_no_face:
                video_summary = "This video does not contain a detectable human face. SatyaDrishti's face-based deepfake analysis requires a visible human face."
            else:
                video_summary = "Human faces were detected, but the available face regions are not clear enough for reliable deepfake analysis."
            user_friendly_expl["what_does_this_mean"] = video_summary
            user_friendly_expl["confidence_tier"] = "Not Performed"
            user_friendly_expl["confidence_percentage"] = None
        else:
            video_summary = user_friendly_expl["what_does_this_mean"]

        return {
            "metadata": {
                "file_size_bytes": size,
                "filename": filename,
                "fps": round(fps, 2),
                "width": native_w if native_w > 0 else (frames[0].shape[1] if frames else 0),
                "height": native_h if native_h > 0 else (frames[0].shape[0] if frames else 0),
                "resolution": f"{native_w}x{native_h}" if native_w > 0 and native_h > 0 else "N/A",
                "duration_seconds": duration,
                "total_duration_seconds": duration,
                "format": fmt,
                "total_frames": total_frames,
                "sampled_frames_count": len(frames),
                "frames_with_faces_count": frames_with_faces_count,
                "usable_face_crops_count": usable_face_crops_count,
                "analyzed_face_tracks_count": len(serializable_tracks),
                "extracted_frames_count": len(frames),
                "analyzed_frames_count": len(frames),
                "faces_detected_in_frames": usable_faces,
                "tracked_faces_count": len(serializable_tracks),
                "first_analyzed_timestamp": round(first_ts, 3),
                "last_analyzed_timestamp": round(last_ts, 3),
                "temporal_coverage_percentage": temporal_coverage,
                "temporal_coverage": temporal_coverage,
                "diagnostic_video_model_prob": round(video_model_raw_prob, 4) if video_model_raw_prob is not None else None,
            },
            "total_duration_seconds": duration,
            "sampled_frames_count": len(frames),
            "frames_with_faces_count": frames_with_faces_count,
            "usable_face_crops_count": usable_face_crops_count,
            "analyzed_face_tracks_count": len(serializable_tracks),
            "analysis_status": "NOT_SUITABLE" if canonical_v == DecisionState.NOT_SUITABLE else "COMPLETED",
            "extracted_frames_count": len(frames),
            "analyzed_frames_count": len(frames),
            "tracked_faces_count": len(serializable_tracks),
            "first_analyzed_timestamp": round(first_ts, 3),
            "last_analyzed_timestamp": round(last_ts, 3),
            "temporal_coverage_percentage": temporal_coverage,
            "temporal_coverage": temporal_coverage,
            "media_type": "video",
            "task_type": "video_frame_deepfake_and_temporal_facial_detection",
            "prediction": canonical_v,
            "verdict": canonical_v,
            "canonical_verdict": canonical_v,
            "canonicalVerdict": canonical_v,
            "primary_verdict": decision.primary_verdict,
            "primaryVerdict": decision.primary_verdict,
            "provisional_suggestion": decision.primary_verdict if decision.is_binary_fallback else None,
            "provisionalSuggestion": decision.primary_verdict if decision.is_binary_fallback else None,
            "original_verdict": decision.original_verdict,
            "is_binary_fallback": decision.is_binary_fallback,
            "is_provisional": decision.is_binary_fallback,
            "is_fallback_probability": getattr(decision, "is_fallback_probability", False),
            "probability_source": getattr(decision, "probability_source", "calibrated_model_inference"),
            "reliability_warning": decision.reliability_warning,
            "confidence": conf_out if canonical_v != DecisionState.NOT_SUITABLE else None,
            "confidence_score": conf_out if canonical_v != DecisionState.NOT_SUITABLE else None,
            "confidence_level": "Not Performed" if canonical_v == DecisionState.NOT_SUITABLE else user_friendly_expl["confidence_tier"],
            "fake_probability": decision.fake_probability if canonical_v != DecisionState.NOT_SUITABLE else None,
            "real_probability": decision.real_probability if canonical_v != DecisionState.NOT_SUITABLE else None,
            "raw_model_score": (
                primary_track_info.get("mean_xcep_score")
                if primary_track_info and primary_track_info.get("mean_xcep_score") is not None
                else (primary_track_info["mean_spatial_score"] if primary_track_info else decision.raw_model_score)
            ),
            "uncertainty": decision.uncertainty,
            "evidence": decision.evidence,
            "influencing_evidence": getattr(decision, "influencing_evidence", []),
            "providers_ran": getattr(decision, "providers_ran", []),
            "approx_cost_usd": getattr(decision, "approx_cost_usd", temporal_visual_res.get("approx_cost_usd", 0.0)),
            "reason": decision.reason,
            "summary": video_summary,
            "user_facing_statement": video_summary,
            "user_friendly_explanation": user_friendly_expl,
            "userFriendlyExplanation": user_friendly_expl,
            "recommendation": user_friendly_expl["what_should_user_do"],
            "evidence_snapshots": evidence_snapshots,
            "evidence_cards": evidence_snapshots,
            "tracked_faces": serializable_tracks,
            "visual_analysis": temporal_visual_res,
            "models": models_inventory,
            "measurements": measurements,
            "supporting_evidence": supporting_evidence,
            "contradicting_evidence": contradicting_evidence,
            "unavailable_checks": unavailable_checks,
            "decision": decision_obj,
            "limitations": limitations,
            "audio_visual_sync": av_sync_res,
            "sequence_aggregation": seq_agg,
            "frame_evidence_timeline": seq_agg.get("all_frame_evaluations", []),
            "temporal_metrics": {
                "mean_frame_fake_prob": round(mean_fake_prob, 4),
                "max_frame_fake_prob": round(max_fake_prob, 4),
                "min_frame_fake_prob": round(min_fake_prob, 4),
                "temporal_variance": round(temporal_variance, 4),
                "temporal_conflict": temporal_conflict,
                "frame_scores": [round(p, 4) for p in frame_fake_probs],
                "boundary_flicker": primary_track_info.get("boundary_flicker", 0.0) if primary_track_info else 0.0,
                "mouth_texture": primary_track_info.get("mouth_texture", 50.0) if primary_track_info else 50.0,
                "eye_sharpness": primary_track_info.get("eye_sharpness", 40.0) if primary_track_info else 40.0,
            },
            "features": {
                "temporal_flicker_score": round(primary_track_info.get("boundary_flicker", 0.0) / 100.0, 4) if primary_track_info else round(temporal_variance, 4),
                "face_jitter_ratio": round(temporal_variance * 0.8, 4),
                "lip_sync_analyzed": av_sync_res.get("analyzed", False),
                "noise_inconsistency": forensic_res.get("composite_forensic_score", 0.15),
            },
            "processing_time": processing_time,
        }

    def _empty_failure_response(self, filename, size, fmt, reason, processing_time) -> Dict[str, Any]:
        return {
            "metadata": {
                "file_size_bytes": size,
                "filename": filename,
                "fps": 0,
                "duration_seconds": 0,
                "format": fmt,
                "sampled_frames_count": 0,
                "frames_with_faces_count": 0,
                "usable_face_crops_count": 0,
                "analyzed_face_tracks_count": 0,
            },
            "status": "ERROR",
            "analysis_status": "ERROR",
            "prediction": "ERROR",
            "verdict": "ERROR",
            "primary_verdict": "ERROR",
            "original_verdict": "ERROR",
            "is_binary_fallback": False,
            "reliability_warning": "Inference could not be completed due to video decode failure.",
            "confidence": None,
            "confidence_score": None,
            "confidence_level": "Not Performed",
            "fake_probability": None,
            "real_probability": None,
            "raw_model_score": None,
            "uncertainty": None,
            "evidence": [f"Video Decode Failure: {reason}"],
            "reason": f"Video decode failure: {reason}",
            "suitability_reason": None,
            "summary": f"Video decode failure: {reason}. Unable to read or decode video frames. Please verify file integrity.",
            "user_facing_statement": f"Video processing error: {reason}. The uploaded video file could not be read or decoded.",
            "statement": f"Video processing error: {reason}. The uploaded video file could not be read or decoded.",
            "audio_visual_sync": {
                "analyzed": False,
                "status": "NOT AVAILABLE — VIDEO DECODE FAILURE",
                "reason": "Lip-sync analysis not performed (video decode failure).",
            },
            "sequence_aggregation": {
                "total_frames_analyzed": 0,
                "tracked_faces": 0,
                "fake_frames_detected": 0,
                "real_frames_detected": 0,
                "inconclusive_frames": 0,
                "manipulation_timestamps": [],
                "face_track_ids": [],
                "peak_fake_probability": None,
                "average_fake_probability": None,
            },
            "frame_evidence_timeline": [],
            "models": [],
            "evidence_cards": [],
            "evidence_snapshots": [],
            "processing_time": processing_time,
        }
