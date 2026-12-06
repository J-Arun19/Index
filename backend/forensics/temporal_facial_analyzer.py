import os
import cv2
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from backend.utils.logger import setup_logger

logger = setup_logger("TemporalFacialAnalyzer")


class TemporalFaceTrack:
    """
    Maintains a continuous temporal history for a single tracked face across video frames.
    Tracks spatial bounding coordinates, neural probabilities, landmark textures,
    eye aperture / blinking patterns, oral cavity motion, and boundary seam flicker.
    """

    def __init__(self, track_id: str, initial_box: Tuple[int, int, int, int], frame_idx: int, timestamp: float):
        self.track_id = track_id
        self.created_at = timestamp
        self.last_seen_frame_idx = frame_idx
        self.last_seen_timestamp = timestamp
        
        self.boxes: List[Tuple[int, int, int, int]] = [initial_box]
        self.normalized_boxes: List[Tuple[float, float, float, float]] = []
        self.frame_indices: List[int] = [frame_idx]
        self.timestamps: List[float] = [timestamp]
        
        self.spatial_fake_probs: List[float] = []
        self.vit_fake_probs: List[float] = []
        self.xcep_fake_probs: List[float] = []
        self.eye_sharpness: List[float] = []
        self.eye_detected_counts: List[int] = []
        self.mouth_texture_vars: List[float] = []
        self.boundary_flickers: List[float] = []
        self.lighting_gradients: List[float] = []
        self.appearance_shifts: List[float] = []
        self.sample_intervals: List[float] = []
        self.prev_hist: Optional[np.ndarray] = None
        self.landmarks_history: List[Dict[str, Any]] = []
        
        # Per-frame specialist classification history
        self.frame_evaluations: List[Dict[str, Any]] = []
        
        # In-memory cached crops (kept to a bounded count to prevent memory leaks)
        self.sampled_crops: List[np.ndarray] = []
        self.sampled_crop_indices: List[int] = []
        self._prev_boundary_patch: Optional[np.ndarray] = None

    @property
    def last_box(self) -> Tuple[int, int, int, int]:
        return self.boxes[-1] if self.boxes else (0, 0, 0, 0)

    @property
    def total_frames(self) -> int:
        return len(self.frame_indices)


class TemporalFacialAnalyzer:
    """
    Temporal Facial Forensics Engine for video stream and upload inspection.
    Implements multi-face tracking and four empirical temporal analyses:
    1. Eye aperture, blinking patterns, and ocular texture sharpness
    2. Mouth and facial movement, oral texture variance, and localized warping
    3. Face-swap blending boundary seams and inter-frame edge flicker
    4. Bilateral facial illumination and reflection consistency
    """

    def __init__(self):
        # Lazy load Haar cascades for fast startup
        self._face_cascade = None
        self._eye_cascade = None
        self.tracks: Dict[str, TemporalFaceTrack] = {}
        self._next_track_idx = 1

    @property
    def face_cascade(self):
        if self._face_cascade is None:
            if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                p = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                self._face_cascade = cv2.CascadeClassifier(p)
        return self._face_cascade

    @property
    def eye_cascade(self):
        if self._eye_cascade is None:
            if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                p = cv2.data.haarcascades + "haarcascade_eye.xml"
                self._eye_cascade = cv2.CascadeClassifier(p)
        return self._eye_cascade

    def reset(self):
        """Resets all tracking states for a fresh video analysis or monitoring session."""
        self.tracks.clear()
        self._next_track_idx = 1

    def match_track(
        self,
        box: Tuple[int, int, int, int],
        img_w: int,
        img_h: int,
        max_dist_threshold: float = 0.28,
        min_iou_threshold: float = 0.15,
    ) -> Optional[TemporalFaceTrack]:
        """
        Associates an incoming face box with an existing active face track using
        normalized centroid distance and bounding IoU.
        """
        bx, by, bw, bh = box
        bcx, bcy = bx + bw / 2.0, by + bh / 2.0

        best_track = None
        best_dist = float("inf")

        for track in self.tracks.values():
            lx, ly, lw, lh = track.last_box
            lcx, lcy = lx + lw / 2.0, ly + lh / 2.0

            norm_dist = np.hypot((bcx - lcx) / max(1, img_w), (bcy - lcy) / max(1, img_h))

            # Calculate Intersection over Union
            xA = max(bx, lx)
            yA = max(by, ly)
            xB = min(bx + bw, lx + lw)
            yB = min(by + bh, ly + lh)
            inter = max(0, xB - xA) * max(0, yB - yA)
            union = (bw * bh) + (lw * lh) - inter
            iou_val = inter / float(union) if union > 0 else 0.0

            if (iou_val >= min_iou_threshold or norm_dist <= max_dist_threshold) and norm_dist < best_dist:
                best_dist = norm_dist
                best_track = track

        return best_track

    def update_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        timestamp: float,
        detected_faces: Optional[List[Tuple[int, int, int, int]]] = None,
        face_landmarks: Optional[List[Dict[str, Any]]] = None,
        max_tracks: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Updates face tracks and extracts empirical temporal signals for each tracked face in the frame.
        Uses adaptive cost-matrix association and anatomical landmark anchoring to ensure persistent identity
        tracking and genuine facial evidence extraction across motion, head pose, and lighting shifts.
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            return []

        img_h, img_w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame

        if detected_faces is None:
            if self.face_cascade is not None:
                detected_faces = [
                    (int(x), int(y), int(w), int(h))
                    for (x, y, w, h) in self.face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(24, 24))
                ]
            else:
                detected_faces = []

        # Filter out tiny spurious detections and pair with landmarks if provided
        valid_pairs = []
        for i, b in enumerate(detected_faces):
            if b[2] >= 20 and b[3] >= 20:
                lm = face_landmarks[i] if (face_landmarks and i < len(face_landmarks)) else None
                valid_pairs.append((b, lm))

        valid_pairs = sorted(valid_pairs, key=lambda pair: pair[0][2] * pair[0][3], reverse=True)[:max_tracks]
        valid_boxes = [p[0] for p in valid_pairs]

        # Adaptive Cost-Matrix Association with recently seen active tracks (within 4.0s of temporal gap)
        active_track_list = [t for t in self.tracks.values() if (timestamp - t.last_seen_timestamp) <= 4.0]
        assignments: Dict[int, TemporalFaceTrack] = {}  # box_idx -> track
        used_track_ids = set()

        if active_track_list and valid_boxes:
            candidates = []
            for b_idx, box in enumerate(valid_boxes):
                bx, by, bw, bh = box
                bcx, bcy = bx + bw / 2.0, by + bh / 2.0
                b_area = bw * bh

                for track in active_track_list:
                    lx, ly, lw, lh = track.last_box
                    lcx, lcy = lx + lw / 2.0, ly + lh / 2.0
                    l_area = lw * lh

                    norm_dist = np.hypot((bcx - lcx) / max(1, img_w), (bcy - lcy) / max(1, img_h))

                    xA = max(bx, lx)
                    yA = max(by, ly)
                    xB = min(bx + bw, lx + lw)
                    yB = min(by + bh, ly + lh)
                    inter = max(0, xB - xA) * max(0, yB - yA)
                    union = b_area + l_area - inter
                    iou_val = inter / float(union) if union > 0 else 0.0

                    area_ratio = min(b_area, l_area) / float(max(1, max(b_area, l_area)))

                    # Adaptive association: supports moving faces when scale remains consistent
                    if iou_val >= 0.10 or (norm_dist <= 0.45 and area_ratio >= 0.35):
                        cost = norm_dist - (0.35 * iou_val) - (0.15 * area_ratio)
                        candidates.append((cost, b_idx, track))

            candidates.sort(key=lambda c: c[0])
            for cost, b_idx, track in candidates:
                if b_idx not in assignments and track.track_id not in used_track_ids:
                    assignments[b_idx] = track
                    used_track_ids.add(track.track_id)

        frame_tracked_results = []
        for b_idx, (box, landmarks) in enumerate(valid_pairs):
            bx, by, bw, bh = box
            track = assignments.get(b_idx)

            if track is None:
                track_id = f"T{self._next_track_idx}"
                self._next_track_idx += 1
                track = TemporalFaceTrack(track_id, box, frame_idx, timestamp)
                self.tracks[track_id] = track
            else:
                track.boxes.append(box)
                track.frame_indices.append(frame_idx)
                track.timestamps.append(timestamp)
                track.last_seen_frame_idx = frame_idx
                track.last_seen_timestamp = timestamp

            norm_box = (
                round(bx / img_w, 4),
                round(by / img_h, 4),
                round(bw / img_w, 4),
                round(bh / img_h, 4),
            )
            track.normalized_boxes.append(norm_box)
            if landmarks:
                track.landmarks_history.append(landmarks)

            # Crop face region
            x1, y1 = max(0, bx), max(0, by)
            x2, y2 = min(img_w, bx + bw), min(img_h, by + bh)
            face_roi_gray = gray[y1:y2, x1:x2]
            face_roi_bgr = frame[y1:y2, x1:x2]

            if face_roi_gray.size == 0 or face_roi_gray.shape[0] < 16 or face_roi_gray.shape[1] < 16:
                continue

            fh, fw = face_roi_gray.shape[:2]

            # Cache up to 10 sample crops evenly across frames
            if len(track.sampled_crops) < 10 or (frame_idx - track.sampled_crop_indices[-1] >= 5):
                track.sampled_crops.append(face_roi_bgr.copy())
                track.sampled_crop_indices.append(frame_idx)

            # -------------------------------------------------------------
            # 1. Eye Aperture & Texture Sharpness (Landmark-Anchored)
            # -------------------------------------------------------------
            eye_roi = None
            if landmarks and landmarks.get("eyes_box"):
                eb = landmarks["eyes_box"]
                ex1, ey1 = max(0, eb[0]), max(0, eb[1])
                ex2, ey2 = min(img_w, eb[0] + eb[2]), min(img_h, eb[1] + eb[3])
                eye_roi = gray[ey1:ey2, ex1:ex2]

            if eye_roi is None or eye_roi.size == 0 or eye_roi.shape[0] < 6 or eye_roi.shape[1] < 6:
                eye_y1 = int(0.18 * fh)
                eye_y2 = int(0.44 * fh)
                eye_x1 = int(0.10 * fw)
                eye_x2 = int(0.90 * fw)
                eye_roi = face_roi_gray[eye_y1:eye_y2, eye_x1:eye_x2]

            num_eyes_detected = 0
            eye_sobel_val = 0.0
            if eye_roi.size > 0 and eye_roi.shape[0] > 6 and eye_roi.shape[1] > 6:
                if self.eye_cascade is not None:
                    try:
                        detected_eyes = self.eye_cascade.detectMultiScale(eye_roi, 1.1, 2, minSize=(10, 10))
                        num_eyes_detected = len(detected_eyes)
                    except Exception:
                        pass
                # Vertical Sobel gradient measures eyelid/crease sharpness and aperture transitions
                sobel_y = cv2.Sobel(eye_roi, cv2.CV_64F, 0, 1, ksize=3)
                eye_sobel_val = float(np.mean(np.abs(sobel_y)))

            track.eye_detected_counts.append(num_eyes_detected)
            track.eye_sharpness.append(round(eye_sobel_val, 2))

            # -------------------------------------------------------------
            # 2. Mouth Texture Variance & Warping (Landmark-Anchored)
            # -------------------------------------------------------------
            mouth_roi = None
            if landmarks and landmarks.get("mouth_box"):
                mb = landmarks["mouth_box"]
                mx1, my1 = max(0, mb[0]), max(0, mb[1])
                mx2, my2 = min(img_w, mb[0] + mb[2]), min(img_h, mb[1] + mb[3])
                mouth_roi = gray[my1:my2, mx1:mx2]

            if mouth_roi is None or mouth_roi.size == 0 or mouth_roi.shape[0] < 6 or mouth_roi.shape[1] < 6:
                mouth_y1 = int(0.64 * fh)
                mouth_y2 = int(0.92 * fh)
                mouth_x1 = int(0.20 * fw)
                mouth_x2 = int(0.80 * fw)
                mouth_roi = face_roi_gray[mouth_y1:mouth_y2, mouth_x1:mouth_x2]

            mouth_var = 0.0
            if mouth_roi.size > 0 and mouth_roi.shape[0] > 6 and mouth_roi.shape[1] > 6:
                mouth_var = float(cv2.Laplacian(mouth_roi, cv2.CV_64F).var())

            track.mouth_texture_vars.append(round(mouth_var, 2))

            # -------------------------------------------------------------
            # 3. Boundary Blending Seam & Motion-Compensated Edge Flicker
            # -------------------------------------------------------------
            margin = max(4, int(bw * 0.10))
            y_out_start = max(0, by - margin)
            y_out_end = min(img_h, by + bh + margin)
            x_out_start = max(0, bx - margin)
            x_out_end = min(img_w, bx + bw + margin)
            border_patch = gray[y_out_start:y_out_end, x_out_start:x_out_end]

            rim_flicker = 0.0
            if border_patch.size > 0 and border_patch.shape[0] > 10 and border_patch.shape[1] > 10:
                border_patch_resized = cv2.resize(border_patch, (96, 96))
                if track._prev_boundary_patch is not None:
                    # Align patches using phase correlation to remove rigid translation
                    try:
                        shift_res, _ = cv2.phaseCorrelate(
                            np.float32(track._prev_boundary_patch),
                            np.float32(border_patch_resized),
                        )
                        dx, dy = shift_res
                        if abs(dx) < 14 and abs(dy) < 14:
                            M = np.float32([[1, 0, dx], [0, 1, dy]])
                            aligned_prev = cv2.warpAffine(track._prev_boundary_patch, M, (96, 96))
                        else:
                            aligned_prev = track._prev_boundary_patch
                    except Exception:
                        aligned_prev = track._prev_boundary_patch

                    diff = cv2.absdiff(border_patch_resized, aligned_prev)
                    rim_mask = np.ones((96, 96), dtype=bool)
                    rim_mask[20:76, 20:76] = False
                    rim_flicker = float(np.mean(diff[rim_mask]))
                track._prev_boundary_patch = border_patch_resized

            track.boundary_flickers.append(round(rim_flicker, 2))
            step_dt = float(timestamp - track.timestamps[-2]) if len(track.timestamps) >= 2 else 0.0
            track.sample_intervals.append(round(step_dt, 3))
            is_dense_boundary_anomalous = bool(rim_flicker > 30.0 and 0.0 < step_dt <= 0.35)

            # -------------------------------------------------------------
            # 4. Bilateral Cheek Illumination Gradient
            # -------------------------------------------------------------
            left_cheek = None
            right_cheek = None
            if landmarks and landmarks.get("left_cheek_box") and landmarks.get("right_cheek_box"):
                lcb = landmarks["left_cheek_box"]
                rcb = landmarks["right_cheek_box"]
                left_cheek = gray[max(0, lcb[1]):min(img_h, lcb[1]+lcb[3]), max(0, lcb[0]):min(img_w, lcb[0]+lcb[2])]
                right_cheek = gray[max(0, rcb[1]):min(img_h, rcb[1]+rcb[3]), max(0, rcb[0]):min(img_w, rcb[0]+rcb[2])]

            if left_cheek is None or right_cheek is None or left_cheek.size == 0 or right_cheek.size == 0:
                cheek_y1 = int(0.35 * fh)
                cheek_y2 = int(0.65 * fh)
                left_cheek = face_roi_gray[cheek_y1:cheek_y2, int(0.12 * fw):int(0.42 * fw)]
                right_cheek = face_roi_gray[cheek_y1:cheek_y2, int(0.58 * fw):int(0.88 * fw)]

            illum_grad = 0.0
            if left_cheek.size > 0 and right_cheek.size > 0:
                l_mean = float(np.mean(left_cheek))
                r_mean = float(np.mean(right_cheek))
                denom = max(1.0, (l_mean + r_mean) / 2.0)
                illum_grad = abs(l_mean - r_mean) / denom

            track.lighting_gradients.append(round(illum_grad, 3))

            # -------------------------------------------------------------
            # 5. Inter-Frame Appearance Shift & Color Continuity
            # -------------------------------------------------------------
            appearance_shift = 0.0
            try:
                crop_hsv = cv2.cvtColor(face_roi_bgr, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([crop_hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
                if track.prev_hist is not None:
                    sim = cv2.compareHist(hist, track.prev_hist, cv2.HISTCMP_CORREL)
                    appearance_shift = max(0.0, 1.0 - float(sim))
                track.prev_hist = hist
            except Exception:
                pass
            track.appearance_shifts.append(round(appearance_shift, 3))

            frame_tracked_results.append({
                "track_id": track.track_id,
                "box": box,
                "box_normalized": norm_box,
                "total_frames_tracked": track.total_frames,
                "eye_sharpness": eye_sobel_val,
                "mouth_texture": mouth_var,
                "boundary_flicker": rim_flicker,
                "step_dt": round(step_dt, 3),
                "is_boundary_anomalous": is_dense_boundary_anomalous,
                "lighting_gradient": illum_grad,
                "appearance_shift": appearance_shift,
            })

        return frame_tracked_results

    def compute_track_forensics(self, track: TemporalFaceTrack) -> Dict[str, Any]:
        """
        Synthesizes the complete empirical temporal forensic profile for a single tracked face.
        """
        n = track.total_frames
        if n == 0:
            return {}

        mouth_vars = track.mouth_texture_vars or [50.0]
        mean_mouth_texture = float(np.mean(mouth_vars))
        min_mouth_texture = float(np.min(mouth_vars))

        eye_sharp = track.eye_sharpness or [40.0]
        mean_eye_sharpness = float(np.mean(eye_sharp))
        min_eye_sharpness = float(np.min(eye_sharp))

        flickers = [f for f in track.boundary_flickers if f > 0]
        mean_boundary_flicker = float(np.mean(flickers)) if flickers else 0.0
        max_boundary_flicker = float(np.max(flickers)) if flickers else 0.0

        # Normalize boundary flicker interpretation by actual elapsed time between sampled frames.
        # Wide sample gaps (> 0.35s) reflect normal head/background motion rather than frame-to-frame seam jitter.
        sample_dts = list(getattr(track, "sample_intervals", []))
        if not sample_dts and len(getattr(track, "timestamps", [])) >= 2:
            sample_dts = [track.timestamps[i] - track.timestamps[i - 1] for i in range(1, len(track.timestamps))]
        positive_dts = [d for d in sample_dts if d > 0]
        median_dt = float(np.median(positive_dts)) if positive_dts else 0.0
        dt_scale = max(1.0, median_dt / 0.35) if median_dt > 0.35 else 1.0
        effective_mean_flicker = mean_boundary_flicker / dt_scale
        effective_max_flicker = max_boundary_flicker / dt_scale

        lighting = track.lighting_gradients or [0.10]
        mean_lighting_gradient = float(np.mean(lighting))

        shifts = track.appearance_shifts or [0.0]
        mean_appearance_shift = float(np.mean(shifts)) if shifts else 0.0

        spatial_scores = track.spatial_fake_probs or [0.10]
        mean_spatial_score = float(np.mean(spatial_scores))
        max_spatial_score = float(np.max(spatial_scores))
        score_variance = float(np.std(spatial_scores))

        vit_scores = track.vit_fake_probs or []
        mean_vit_score = round(float(np.mean(vit_scores)), 3) if vit_scores else None
        max_vit_score = round(float(np.max(vit_scores)), 3) if vit_scores else None
        is_model_conflict = bool(vit_scores and abs(float(np.mean(vit_scores)) - mean_spatial_score) >= 0.40)

        xcep_scores = track.xcep_fake_probs or []
        mean_xcep_score = round(float(np.mean(xcep_scores)), 3) if xcep_scores else None
        max_xcep_score = round(float(np.max(xcep_scores)), 3) if xcep_scores else None

        # -------------------------------------------------------------
        # Empirical Indicators of Manipulation
        # -------------------------------------------------------------
        # DeepFakes & Face Swaps exhibit:
        # a) Boundary Seam Jitter: mean_boundary_flicker > 32.0
        # b) Oral Cavity Smoothing: mean_mouth_texture < 25.0
        # c) Loss of Fine Ocular Sharpness: mean_eye_sharpness < 28.0
        # d) Inter-Frame Appearance Shift: mean_appearance_shift > 0.30
        # e) Persistent or elevated neural classification scores (mean > 0.30 or max > 0.45)
        is_boundary_anomalous = bool(effective_mean_flicker > 32.0 or (effective_mean_flicker > 25.0 and effective_max_flicker > 50.0))
        is_mouth_smoothed = bool(mean_mouth_texture < 24.0 and min_mouth_texture < 18.0)
        is_eye_smoothed = bool(mean_eye_sharpness < 25.0)
        is_lighting_asymmetric = bool(mean_lighting_gradient > 0.20)
        is_appearance_unstable = bool(mean_appearance_shift > 0.30)
        is_neural_suspicious = bool(mean_spatial_score >= 0.32 or max_spatial_score >= 0.48)

        # Count corroborated empirical signals
        anomaly_count = sum([
            is_boundary_anomalous,
            is_mouth_smoothed,
            is_eye_smoothed,
            is_lighting_asymmetric,
            is_appearance_unstable,
            is_neural_suspicious,
        ])

        # Synthesize temporal manipulation score [0.0, 1.0]
        # Calibrate flicker factor smoothly with threshold at 22.0
        if effective_mean_flicker > 22.0 or effective_max_flicker > 34.0:
            flicker_factor = min(1.0, max(0.40, (effective_mean_flicker - 15.0) / 30.0))
        else:
            flicker_factor = min(0.30, effective_mean_flicker / 45.0)
        
        mouth_factor = max(0.0, 1.0 - (mean_mouth_texture / 80.0)) if is_mouth_smoothed else 0.15
        eye_factor = max(0.0, 1.0 - (mean_eye_sharpness / 60.0)) if is_eye_smoothed else 0.15
        light_factor = min(1.0, mean_lighting_gradient / 0.25)

        # Baseline spatial component from neural classifiers
        neural_baseline = mean_spatial_score
        if mean_xcep_score is not None and mean_vit_score is not None:
            neural_baseline = float(0.60 * mean_xcep_score + 0.30 * mean_vit_score + 0.10 * mean_spatial_score)
        elif mean_xcep_score is not None:
            neural_baseline = float(0.75 * mean_xcep_score + 0.25 * mean_spatial_score)
        elif mean_vit_score is not None:
            neural_baseline = float(0.65 * mean_vit_score + 0.35 * mean_spatial_score)

        temporal_manipulation_score = float(
            0.50 * neural_baseline
            + 0.25 * flicker_factor
            + 0.15 * mouth_factor
            + 0.10 * light_factor
        )

        # Localized manipulated-segment check: preserves intermittent partial swaps
        # (e.g., >= 3 extreme Xception frames >= 0.97 including consecutive sampled frames)
        # even when wide sampling intervals prevent seam-flicker inference.
        extreme_fake_indices = [
            idx
            for idx, ev in enumerate(track.frame_evaluations)
            if ev.get("verdict_support") == "SUPPORTS_FAKE"
            and (ev.get("xcep_score") or 0.0) >= 0.97
        ]
        has_consecutive_extreme = any(
            extreme_fake_indices[k + 1] == extreme_fake_indices[k] + 1
            for k in range(len(extreme_fake_indices) - 1)
        )
        has_localized_fake_segment = bool(len(extreme_fake_indices) >= 3 and has_consecutive_extreme)

        return {
            "track_id": track.track_id,
            "total_frames_analyzed": n,
            "mean_spatial_score": round(mean_spatial_score, 3),
            "max_spatial_score": round(max_spatial_score, 3),
            "mean_vit_score": mean_vit_score,
            "max_vit_score": max_vit_score,
            "mean_xcep_score": mean_xcep_score,
            "max_xcep_score": max_xcep_score,
            "is_model_conflict": is_model_conflict,
            "score_variance": round(score_variance, 3),
            "mean_boundary_flicker": round(mean_boundary_flicker, 2),
            "max_boundary_flicker": round(max_boundary_flicker, 2),
            "mean_mouth_texture": round(mean_mouth_texture, 1),
            "mean_eye_sharpness": round(mean_eye_sharpness, 1),
            "mean_lighting_gradient": round(mean_lighting_gradient, 3),
            "mean_appearance_shift": round(mean_appearance_shift, 3),
            "temporal_manipulation_score": round(temporal_manipulation_score, 3),
            "anomaly_count": anomaly_count,
            "is_boundary_anomalous": is_boundary_anomalous,
            "is_mouth_smoothed": is_mouth_smoothed,
            "is_eye_smoothed": is_eye_smoothed,
            "is_lighting_asymmetric": is_lighting_asymmetric,
            "is_appearance_unstable": is_appearance_unstable,
            "is_neural_suspicious": is_neural_suspicious,
            "has_localized_fake_segment": has_localized_fake_segment,
        }

    def record_frame_evaluation(
        self,
        track_id: str,
        frame_idx: int,
        timestamp: float,
        box: Tuple[int, int, int, int],
        spatial_score: Optional[float] = None,
        xcep_score: Optional[float] = None,
        vit_score: Optional[float] = None,
        is_boundary_anomalous: bool = False,
    ) -> Dict[str, Any]:
        """
        Computes calibrated 3-state frame classification (SUPPORTS_FAKE, SUPPORTS_REAL, INCONCLUSIVE)
        and attaches it to the tracked face history.
        Specialist face-swap detectors (Xception, ViT) are preserved and never diluted by weak spatial baselines.
        """
        # Determine fused fake probability for this frame
        has_multi_detector = (xcep_score is not None and vit_score is not None)
        if has_multi_detector:
            if xcep_score >= 0.70 and vit_score >= 0.70:
                fused_p = float(0.55 * xcep_score + 0.45 * vit_score)
            elif xcep_score >= 0.94 and vit_score < 0.35:
                # Preserve high-confidence Xception face-swap/reenactment signal when ViT misses video compression swaps
                fused_p = float(0.75 * xcep_score + 0.15 * vit_score + 0.10 * (spatial_score or 0.10))
            else:
                fused_p = float(0.55 * xcep_score + 0.35 * vit_score + 0.10 * (spatial_score or 0.10))
        elif xcep_score is not None:
            # If spatial CNN strongly indicates authentic (< 0.25) without boundary anomaly,
            # blend spatial baseline to prevent an uncorroborated single detector from dominating.
            if spatial_score is not None and spatial_score <= 0.25 and not is_boundary_anomalous:
                fused_p = float(0.50 * xcep_score + 0.50 * spatial_score)
            elif xcep_score >= 0.70:
                fused_p = float(0.85 * xcep_score + 0.15 * (spatial_score or 0.10))
            else:
                fused_p = float(0.75 * xcep_score + 0.25 * (spatial_score or 0.10))
        elif vit_score is not None:
            if spatial_score is not None and spatial_score <= 0.25 and not is_boundary_anomalous:
                fused_p = float(0.50 * vit_score + 0.50 * spatial_score)
            elif vit_score >= 0.70:
                fused_p = float(0.85 * vit_score + 0.15 * (spatial_score or 0.10))
            else:
                fused_p = float(0.75 * vit_score + 0.25 * (spatial_score or 0.10))
        elif spatial_score is not None:
            fused_p = float(spatial_score)
        else:
            fused_p = 0.50

        # Calibrated 3-state label
        # SUPPORTS_FAKE: requires genuine corroboration across detectors, sustained high-certainty Xception,
        # or corroborated spatial/boundary cues. Isolated ViT spikes on compressed video must not force FAKE
        # when XceptionNet contradicts them.
        multi_detector_fake = bool(
            has_multi_detector
            and (
                (xcep_score >= 0.65 and vit_score >= 0.60)
                or (xcep_score >= 0.85 and vit_score >= 0.45)
            )
        )
        spatial_elevated = bool(spatial_score is not None and spatial_score >= 0.48)
        xcep_dominant_fake = bool(
            xcep_score is not None
            and (
                (xcep_score >= 0.97)
                or (xcep_score >= 0.94 and ((vit_score is not None and vit_score >= 0.30) or spatial_elevated))
            )
        )
        single_detector_corroborated = bool(
            (not has_multi_detector and xcep_score is not None and xcep_score >= 0.70 and (spatial_elevated or is_boundary_anomalous))
            or (not has_multi_detector and vit_score is not None and vit_score >= 0.70 and (spatial_elevated or is_boundary_anomalous))
            or xcep_dominant_fake
        )
        boundary_boosted = bool(
            is_boundary_anomalous
            and (xcep_score is None or xcep_score >= 0.60)
            and (fused_p >= 0.55 or (xcep_score is not None and xcep_score >= 0.60))
        )

        # Cross-detector and spatial contradiction checks (active both with and without multi-detector)
        is_contradicted = bool(
            (
                has_multi_detector
                and (
                    (vit_score >= 0.65 and xcep_score < 0.45 and (spatial_score is None or spatial_score < 0.55))
                    or (0.60 <= xcep_score < 0.90 and vit_score < 0.25 and (spatial_score is None or spatial_score < 0.48))
                )
            )
            or (
                not has_multi_detector
                and (
                    (xcep_score is not None and xcep_score >= 0.60 and spatial_score is not None and spatial_score <= 0.25 and not is_boundary_anomalous)
                    or (vit_score is not None and vit_score >= 0.60 and spatial_score is not None and spatial_score <= 0.25 and not is_boundary_anomalous)
                )
            )
        )

        if not is_contradicted and (multi_detector_fake or single_detector_corroborated or boundary_boosted or (fused_p >= 0.75 and spatial_elevated)):
            label = "SUPPORTS_FAKE"
            strength = "STRONG" if (fused_p >= 0.80 or multi_detector_fake or (is_boundary_anomalous and fused_p >= 0.70)) else "MODERATE"
        elif (
            fused_p <= 0.45
            and (xcep_score is None or xcep_score <= 0.60 or (spatial_score is not None and spatial_score <= 0.15 and not is_boundary_anomalous))
            and (vit_score is None or vit_score <= 0.60 or (spatial_score is not None and spatial_score <= 0.15 and not is_boundary_anomalous))
            and (spatial_score is None or spatial_score <= 0.50)
            and not is_boundary_anomalous
        ):
            label = "SUPPORTS_REAL"
            strength = "CONSISTENT_NATURAL" if fused_p <= 0.25 else "MODERATE"
        else:
            label = "INCONCLUSIVE"
            strength = "INDETERMINATE"

        eval_item = {
            "track_id": track_id,
            "face_track_id": track_id,
            "frame_idx": frame_idx,
            "frame_index": frame_idx,
            "timestamp": round(timestamp, 3),
            "formatted_timestamp": f"{int(timestamp // 60):02d}:{int(timestamp % 60):02d}",
            "box": list(box),
            "spatial_score": round(spatial_score, 4) if spatial_score is not None else None,
            "xcep_score": round(xcep_score, 4) if xcep_score is not None else None,
            "xcep_fake_prob": round(xcep_score, 4) if xcep_score is not None else None,
            "vit_score": round(vit_score, 4) if vit_score is not None else None,
            "vit_fake_prob": round(vit_score, 4) if vit_score is not None else None,
            "fake_probability": round(fused_p, 4),
            "fused_fake_prob": round(fused_p, 4),
            "verdict_support": label,
            "state": label,
            "evidence_strength": strength,
        }

        if track_id in self.tracks:
            self.tracks[track_id].frame_evaluations.append(eval_item)

        return eval_item

    def get_sequence_aggregation(self, fps: float = 30.0) -> Dict[str, Any]:
        """
        Aggregates frame-level specialist evidence across the entire video sequence.
        """
        all_evals = []
        for track in self.tracks.values():
            all_evals.extend(track.frame_evaluations)

        # Unique frames analyzed
        unique_frame_indices = sorted(list(set(e["frame_idx"] for e in all_evals)))
        total_frames_analyzed = len(unique_frame_indices)

        # Frame-level verdicts grouped by frame_idx
        fake_frames = 0
        real_frames = 0
        inconclusive_frames = 0
        manipulation_timestamps = []

        for f_idx in unique_frame_indices:
            f_evals = [e for e in all_evals if e["frame_idx"] == f_idx]
            has_fake = any(e["verdict_support"] == "SUPPORTS_FAKE" for e in f_evals)
            has_real = any(e["verdict_support"] == "SUPPORTS_REAL" for e in f_evals)
            
            ts_sec = f_evals[0]["timestamp"] if f_evals else (f_idx / max(1.0, fps))
            ts_str = f"{int(ts_sec // 60):02d}:{int(ts_sec % 60):02d}"

            if has_fake:
                fake_frames += 1
                max_fake_item = max(f_evals, key=lambda e: e["fake_probability"])
                manipulation_timestamps.append({
                    "frame_index": f_idx,
                    "timestamp_seconds": round(ts_sec, 2),
                    "formatted_timestamp": ts_str,
                    "fake_probability": max_fake_item["fake_probability"],
                    "track_id": max_fake_item["track_id"],
                })
            elif has_real and all(e["verdict_support"] == "SUPPORTS_REAL" for e in f_evals):
                real_frames += 1
            else:
                inconclusive_frames += 1

        all_probs = [e["fake_probability"] for e in all_evals] if all_evals else [0.50]
        peak_fake_prob = round(float(np.max(all_probs)), 4) if all_probs else 0.50
        avg_fake_prob = round(float(np.mean(all_probs)), 4) if all_probs else 0.50
        first_ts = min([e["timestamp"] for e in all_evals]) if all_evals else 0.0
        last_ts = max([e["timestamp"] for e in all_evals]) if all_evals else 0.0

        return {
            "total_frames_analyzed": total_frames_analyzed,
            "tracked_faces": len(self.tracks),
            "fake_frames_detected": fake_frames,
            "real_frames_detected": real_frames,
            "inconclusive_frames": inconclusive_frames,
            "manipulation_timestamps": manipulation_timestamps,
            "face_track_ids": list(self.tracks.keys()),
            "peak_fake_probability": peak_fake_prob,
            "average_fake_probability": avg_fake_prob,
            "first_timestamp_seconds": round(first_ts, 3),
            "last_timestamp_seconds": round(last_ts, 3),
            "all_frame_evaluations": all_evals,
        }
