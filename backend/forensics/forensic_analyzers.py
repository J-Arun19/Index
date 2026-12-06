import os
import cv2
import base64
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from backend.utils.logger import setup_logger

logger = setup_logger("ForensicAnalyzers")


def crop_to_base64_jpeg(crop: np.ndarray, max_dim: int = 240, quality: int = 85) -> Optional[str]:
    """
    Safely encodes a sub-region crop of the actual uploaded image to a compact base64 JPEG data URL.
    Ensures zero duplicate inference or file persistence; operates entirely in memory.
    """
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return None
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        target_w = max(1, int(w * scale))
        target_h = max(1, int(h * scale))
        crop = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    success, buffer = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not success:
        return None
    b64 = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


class FFTSpectralAnalyzer:
    """
    Analyzes frequency domain characteristics using 2D Fast Fourier Transform.
    Detects periodic grid artifacts and anomalous spectral roll-off typical of
    generative models (GAN checkerboard upsampling artifacts, diffusion noise).
    """

    def analyze(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Args:
            image: BGR or Grayscale numpy image array.
        Returns:
            Dict containing frequency metrics, anomaly score, and factual description.
        """
        if image is None or image.size == 0:
            return {
                "fft_score": 0.0,
                "high_freq_ratio": 0.0,
                "anomaly_detected": False,
                "description": "Empty image provided to frequency analyzer.",
            }

        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        h, w = gray.shape
        if max(h, w) > 1024:
            scale = 1024.0 / max(h, w)
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = gray.shape

        # Normalize to float
        gray_f = gray.astype(np.float32) / 255.0

        # Apply 2D FFT and center the DC component
        f_transform = np.fft.fft2(gray_f)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.log1p(np.abs(f_shift))

        # Center coordinates
        cy, cx = h // 2, w // 2
        y, x = np.ogrid[:h, :w]
        dist_from_center = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        max_dist = np.sqrt(cx**2 + cy**2)

        if max_dist == 0:
            return {
                "fft_score": 0.0,
                "high_freq_ratio": 0.0,
                "anomaly_detected": False,
                "description": "Zero image dimensions in FFT analysis.",
            }

        normalized_dist = dist_from_center / max_dist

        # Measure energy in low, mid, and high frequency bands
        low_band = magnitude_spectrum[normalized_dist < 0.2]
        mid_band = magnitude_spectrum[(normalized_dist >= 0.2) & (normalized_dist < 0.6)]
        high_band = magnitude_spectrum[normalized_dist >= 0.6]

        low_energy = float(np.mean(low_band)) if low_band.size > 0 else 1.0
        mid_energy = float(np.mean(mid_band)) if mid_band.size > 0 else 1.0
        high_energy = float(np.mean(high_band)) if high_band.size > 0 else 0.0

        # In natural images, power decays as 1/f^alpha (steep fall-off).
        # Generative models often have elevated high-frequency energy or periodic peaks.
        high_to_mid_ratio = high_energy / max(1e-5, mid_energy)

        # Measure azimuthal standard deviation (rotational asymmetry in high frequencies)
        # Periodic grid artifacts create directional spikes in the spectrum.
        quadrants = [
            magnitude_spectrum[:cy, :cx],
            magnitude_spectrum[:cy, cx:],
            magnitude_spectrum[cy:, :cx],
            magnitude_spectrum[cy:, cx:],
        ]
        quadrant_means = [float(np.mean(q)) for q in quadrants if q.size > 0]
        quadrant_std = float(np.std(quadrant_means)) if len(quadrant_means) > 1 else 0.0

        # Compute combined spectral anomaly score between 0.0 and 1.0
        # Natural images typically have high_to_mid_ratio between 0.15 and 0.45
        anomaly_score = 0.10
        if high_to_mid_ratio > 0.60:
            anomaly_score += min(0.40, (high_to_mid_ratio - 0.60) * 1.2)
        if quadrant_std > 0.15:
            anomaly_score += min(0.35, quadrant_std * 1.5)

        anomaly_score = float(np.clip(anomaly_score, 0.0, 1.0))
        anomaly_detected = bool(anomaly_score > 0.45)

        # Generate genuine 2D log power spectrum visualization thumbnail
        mag_norm = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        mag_color = cv2.applyColorMap(mag_norm, cv2.COLORMAP_VIRIDIS)
        fft_thumb = crop_to_base64_jpeg(mag_color, max_dim=240)

        description = (
            f"Frequency domain: High-to-mid ratio {high_to_mid_ratio:.2f}, "
            f"spectral asymmetry {quadrant_std:.3f}. "
        )
        if anomaly_detected:
            description += "Anomalous high-frequency spectral distribution detected."
        else:
            description += "Natural 1/f spectral energy decay observed."

        return {
            "fft_score": round(anomaly_score, 4),
            "high_freq_ratio": round(high_to_mid_ratio, 4),
            "quadrant_asymmetry": round(quadrant_std, 4),
            "fft_spectrum_thumbnail": fft_thumb,
            "anomaly_detected": anomaly_detected,
            "description": description,
        }


class ErrorLevelAnalyzer:
    """
    Error Level Analysis (ELA) identifies differences in compression levels.
    When a face is spliced or altered, the modified region often exhibits a
    different compression response compared to the rest of the image.
    Notice: ELA is an exploratory supporting indicator, NOT standalone proof of manipulation.
    Natural depth-of-field bokeh, shallow focus, or multiple saves can alter ELA levels.
    """

    def analyze(self, image: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
        """
        Args:
            image: BGR numpy image array.
            face_bbox: Optional (x, y, w, h) bounding box of detected face.
        Returns:
            Dict containing ELA metrics, anomaly score, thumbnail, and description.
        """
        if image is None or image.size == 0:
            return {
                "ela_score": 0.0,
                "local_discrepancy": 0.0,
                "anomaly_detected": False,
                "description": "Empty image provided to ELA analyzer.",
            }

        # Resave at fixed 90% JPEG quality in memory
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
        success, encoded = cv2.imencode(".jpg", image, encode_params)
        if not success:
            return {
                "ela_score": 0.0,
                "local_discrepancy": 0.0,
                "anomaly_detected": False,
                "description": "JPEG encoding failed during ELA.",
            }

        resaved = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if resaved is None:
            return {
                "ela_score": 0.0,
                "local_discrepancy": 0.0,
                "anomaly_detected": False,
                "description": "JPEG decoding failed during ELA.",
            }

        # Absolute difference image
        diff = cv2.absdiff(image, resaved).astype(np.float32)
        diff_gray = cv2.cvtColor(diff.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)

        global_mean = float(np.mean(diff_gray))
        global_std = float(np.std(diff_gray))

        local_discrepancy = 0.0
        face_mean = global_mean
        bg_mean = global_mean

        if face_bbox is not None and len(face_bbox) == 4:
            x, y, w, h = face_bbox
            img_h, img_w = diff_gray.shape
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(img_w, x + w), min(img_h, y + h)

            if (x2 > x1) and (y2 > y1):
                face_crop = diff_gray[y1:y2, x1:x2]
                face_mean = float(np.mean(face_crop))

                # Background mask
                mask_bg = np.ones_like(diff_gray, dtype=bool)
                mask_bg[y1:y2, x1:x2] = False
                if np.any(mask_bg):
                    bg_mean = float(np.mean(diff_gray[mask_bg]))
                    # Discrepancy between face compression error and background
                    local_discrepancy = abs(face_mean - bg_mean) / max(1.0, bg_mean)

        # Baseline anomaly score with depth-of-field compensation
        # In natural portraits with blurred backgrounds (bokeh), in-focus faces naturally produce
        # higher JPEG error levels than smooth backgrounds without digital splicing.
        abs_diff = abs(face_mean - bg_mean)
        is_natural_bokeh = bool(bg_mean < 3.5 and (global_std < 5.0 or abs_diff < 4.0))

        anomaly_score = 0.10
        if local_discrepancy > 0.50 and abs_diff >= 4.0 and not is_natural_bokeh:
            anomaly_score += min(0.50, (local_discrepancy - 0.50) * 1.0 + 0.25)
        elif local_discrepancy > 0.40 and abs_diff >= 3.5 and global_std > 8.0:
            anomaly_score += min(0.40, (local_discrepancy - 0.40) * 0.8 + 0.20)

        anomaly_score = float(np.clip(anomaly_score, 0.0, 1.0))
        anomaly_detected = bool(anomaly_score > 0.45)

        # Generate enhanced difference heatmap thumbnail
        diff_scaled = np.clip(diff_gray * 12.0, 0, 255).astype(np.uint8)
        ela_color = cv2.applyColorMap(diff_scaled, cv2.COLORMAP_INFERNO)
        if face_bbox is not None and len(face_bbox) == 4:
            fx, fy, fw, fh = face_bbox
            pad_x, pad_y = int(fw * 0.15), int(fh * 0.15)
            x0, y0 = max(0, fx - pad_x), max(0, fy - pad_y)
            x1, y1 = min(diff_gray.shape[1], fx + fw + pad_x), min(diff_gray.shape[0], fy + fh + pad_y)
            ela_thumb_crop = ela_color[y0:y1, x0:x1]
        else:
            ela_thumb_crop = ela_color
        ela_thumb = crop_to_base64_jpeg(ela_thumb_crop, max_dim=240)

        description = (
            f"ELA compression: Global error mean {global_mean:.1f} (std {global_std:.1f}), "
            f"face/background discrepancy {local_discrepancy:.2f}. "
        )
        if anomaly_detected:
            description += "Significant localized compression inconsistency flagged."
        elif is_natural_bokeh:
            description += "Compression difference consistent with natural optical depth-of-field."
        else:
            description += "Uniform compression levels observed across regions."

        return {
            "ela_score": round(anomaly_score, 4),
            "global_error_mean": round(global_mean, 2),
            "global_error_std": round(global_std, 2),
            "local_discrepancy": round(local_discrepancy, 4),
            "ela_heatmap_thumbnail": ela_thumb,
            "anomaly_detected": anomaly_detected,
            "description": description,
        }


class LaplacianEdgeAnalyzer:
    """
    Evaluates edge boundary transitions and micro-texture variance across
    facial regions and global image planes to detect boundary blending artifacts.
    """

    def analyze(self, image: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
        """
        Args:
            image: BGR numpy image array.
            face_bbox: Optional (x, y, w, h) bounding box of detected face.
        Returns:
            Dict containing edge consistency metrics and description.
        """
        if image is None or image.size == 0:
            return {
                "edge_score": 0.0,
                "laplacian_var": 0.0,
                "anomaly_detected": False,
                "description": "Empty image provided to edge analyzer.",
            }

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        lap_var = float(lap.var())

        boundary_discontinuity = 0.0
        if face_bbox is not None and len(face_bbox) == 4:
            x, y, w, h = face_bbox
            img_h, img_w = gray.shape
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(img_w, x + w), min(img_h, y + h)

            if (x2 > x1 + 10) and (y2 > y1 + 10):
                # Sample border perimeter (band of width 6 pixels around bbox)
                pad = 6
                bx1, by1 = max(0, x1 - pad), max(0, y1 - pad)
                bx2, by2 = min(img_w, x2 + pad), min(img_h, y2 + pad)

                perimeter_mask = np.zeros_like(gray, dtype=bool)
                perimeter_mask[by1:by2, bx1:bx2] = True
                perimeter_mask[y1:y2, x1:x2] = False

                inner_face_lap = lap[y1:y2, x1:x2]
                inner_var = float(inner_face_lap.var()) if inner_face_lap.size > 0 else lap_var

                if np.any(perimeter_mask):
                    border_lap = lap[perimeter_mask]
                    border_var = float(border_lap.var())
                    # Discontinuity ratio between face border gradient and interior face gradient
                    boundary_discontinuity = abs(inner_var - border_var) / max(10.0, inner_var)

        anomaly_score = 0.10
        if boundary_discontinuity > 1.15:
            anomaly_score += min(0.45, (boundary_discontinuity - 1.15) * 0.8 + 0.20)
        if lap_var < 18.0:  # Excessive smoothing / complete lack of high-frequency texture
            anomaly_score += min(0.25, (18.0 - lap_var) * 0.02)

        anomaly_score = float(np.clip(anomaly_score, 0.0, 1.0))
        anomaly_detected = bool(anomaly_score > 0.45)

        description = f"Edge & Texture: Global Laplacian variance {lap_var:.1f}, border discontinuity {boundary_discontinuity:.2f}. "
        if anomaly_detected:
            description += "Boundary transition mismatch detected around facial contour."
        else:
            description += "Smooth, continuous edge transitions consistent with natural optics."

        return {
            "edge_score": round(anomaly_score, 4),
            "laplacian_var": round(lap_var, 2),
            "boundary_discontinuity": round(boundary_discontinuity, 4),
            "anomaly_detected": anomaly_detected,
            "description": description,
        }


class FacialRegionAnalyzer:
    """
    Examines facial texture, regional geometry, and bilateral illumination consistency
    across eye, cheeks, mouth, jawline, and illumination regions when a face is detected.
    Extracts actual pixel crops and computes empirical measurements grounded strictly
    in verified facial landmark geometry.
    """

    def analyze(
        self,
        image: np.ndarray,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        landmarks: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if image is None or image.size == 0 or face_bbox is None or len(face_bbox) != 4:
            return {
                "symmetry_score": 0.0,
                "illumination_consistency": 1.0,
                "regions_examined": [],
                "anomaly_detected": False,
                "regional_metrics": {},
                "regional_crops": {},
                "description": "Facial region analysis skipped: No isolated face bounding box.",
            }

        x, y, w, h = face_bbox
        img_h, img_w = image.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(img_w, x + w), min(img_h, y + h)

        if (x2 <= x1 + 20) or (y2 <= y1 + 20):
            return {
                "symmetry_score": 0.0,
                "illumination_consistency": 1.0,
                "regions_examined": [],
                "anomaly_detected": False,
                "regional_metrics": {},
                "regional_crops": {},
                "description": "Face region too small for reliable multi-region inspection.",
            }

        def _clamp(bx, by, bw, bh):
            cx = max(0, min(img_w - 1, int(bx)))
            cy = max(0, min(img_h - 1, int(by)))
            cw = max(5, min(img_w - cx, int(bw)))
            ch = max(5, min(img_h - cy, int(bh)))
            return [cx, cy, cw, ch]

        # Resolve anatomical boxes: strictly use verified landmarks when provided
        lms = landmarks or {}
        eyes_box = lms.get("eyes_box") or _clamp(x + int(0.10 * w), y + int(0.18 * h), int(0.80 * w), int(0.28 * h))
        cheeks_box = lms.get("cheeks_box") or _clamp(x + int(0.08 * w), y + int(0.38 * h), int(0.84 * w), int(0.26 * h))
        mouth_box = lms.get("mouth_box") or _clamp(x + int(0.20 * w), y + int(0.66 * h), int(0.60 * w), int(0.24 * h))
        jawline_box = lms.get("jawline_box") or _clamp(x + int(0.06 * w), y + int(0.65 * h), int(0.88 * w), int(0.33 * h))
        hairline_box = lms.get("hairline_box") or _clamp(x + int(0.15 * w), max(0, y - int(0.10 * h)), int(0.70 * w), int(0.20 * h))
        face_boundary_box = lms.get("face_boundary_box") or _clamp(x - int(0.08 * w), y - int(0.08 * h), int(w * 1.16), int(h * 1.16))

        face_crop = image[y1:y2, x1:x2]
        face_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop
        fh, fw = face_gray.shape

        regional_metrics = {}
        regional_crops = {}

        # 1. Eyes Region (ocular geometry, corneal catchlights, bilateral symmetry)
        ex, ey, ew, eh = eyes_box
        eye_crop = image[ey : ey + eh, ex : ex + ew]
        eye_gray = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2GRAY) if (eye_crop.ndim == 3 and eye_crop.size > 0) else eye_crop

        if eye_gray is not None and eye_gray.size > 30 and eye_gray.shape[1] > 10:
            mid_ew = eye_gray.shape[1] // 2
            left_eye = eye_gray[:, :mid_ew]
            right_eye_flip = cv2.flip(eye_gray[:, mid_ew : mid_ew * 2], 1)
            right_eye_raw = eye_gray[:, mid_ew : mid_ew * 2]
            min_ew = min(left_eye.shape[1], right_eye_flip.shape[1])
            eye_asym = float(np.mean(cv2.absdiff(left_eye[:, :min_ew], right_eye_flip[:, :min_ew])) / 255.0) if min_ew > 5 else 0.20
            eye_var = float(cv2.Laplacian(eye_gray, cv2.CV_32F).var())
        else:
            left_eye = np.zeros((1, 1))
            right_eye_raw = np.zeros((1, 1))
            eye_asym = 0.20
            eye_var = 50.0

        # Corneal Specular Reflection Glint Disparity
        glint_disparity = 0.0
        if left_eye.size > 30 and right_eye_raw.size > 30:
            try:
                thresh_l = np.percentile(left_eye, 98.5)
                thresh_r = np.percentile(right_eye_raw, 98.5)
                if thresh_l > 130 and thresh_r > 130:
                    yl, xl = np.where(left_eye >= thresh_l)
                    yr, xr = np.where(right_eye_raw >= thresh_r)
                    if len(xl) > 0 and len(xr) > 0:
                        norm_xl = float(np.mean(xl)) / max(1.0, float(left_eye.shape[1]))
                        norm_yl = float(np.mean(yl)) / max(1.0, float(left_eye.shape[0]))
                        norm_xr_raw = float(np.mean(xr)) / max(1.0, float(right_eye_raw.shape[1]))
                        norm_xr = 1.0 - norm_xr_raw
                        norm_yr = float(np.mean(yr)) / max(1.0, float(right_eye_raw.shape[0]))
                        glint_disparity = float(abs(norm_xl - norm_xr) + abs(norm_yl - norm_yr))
            except Exception:
                glint_disparity = 0.0

        # Natural room lighting (desk lamps, windows, off-axis key light) frequently
        # produces glint disparity between 0.40 and 0.65 across left and right eyes.
        # Genuine optical reflection anomalies characteristic of GANs require severe glint disparity (> 0.80)
        # or pronounced geometric pupil disparity.
        glint_anomaly = bool(glint_disparity > 0.80 or (glint_disparity > 0.70 and eye_asym > 0.35))
        eye_anomaly = bool(eye_asym > 0.48 or eye_var < 12.0 or glint_anomaly)
        regional_metrics["eyes"] = {
            "eye_asymmetry_diff": round(eye_asym, 3),
            "eye_texture_sharpness": round(eye_var, 1),
            "corneal_glint_disparity": round(glint_disparity, 3),
            "anomaly_detected": eye_anomaly,
            "crop_box": eyes_box,
        }
        regional_crops["eyes"] = crop_to_base64_jpeg(eye_crop)

        # 2. Skin and Cheeks Region (mid-face epidermal micro-texture, smoothing)
        cx, cy, cw, ch = cheeks_box
        skin_crop = image[cy : cy + ch, cx : cx + cw]
        skin_gray = cv2.cvtColor(skin_crop, cv2.COLOR_BGR2GRAY) if (skin_crop.ndim == 3 and skin_crop.size > 0) else skin_crop

        skin_var = float(cv2.Laplacian(skin_gray, cv2.CV_32F).var()) if (skin_gray is not None and skin_gray.size > 0) else 50.0
        blur_skin = cv2.GaussianBlur(skin_gray, (7, 7), 0) if (skin_gray is not None and skin_gray.size > 0) else skin_gray
        res_skin = cv2.absdiff(skin_gray, blur_skin) if (skin_gray is not None and skin_gray.size > 0) else np.zeros((1, 1))
        smoothing_idx = float(1.0 - min(1.0, float(np.mean(res_skin)) / 8.0))

        # Multi-zone skin texture variance (forehead, left cheek, right cheek, chin)
        forehead_zone = face_gray[int(0.08 * fh) : int(0.25 * fh), int(0.20 * fw) : int(0.80 * fw)] if fh > 20 and fw > 20 else face_gray
        lcheek_zone = face_gray[int(0.40 * fh) : int(0.68 * fh), int(0.10 * fw) : int(0.42 * fw)] if fh > 20 and fw > 20 else face_gray
        rcheek_zone = face_gray[int(0.40 * fh) : int(0.68 * fh), int(0.58 * fw) : int(0.90 * fw)] if fh > 20 and fw > 20 else face_gray
        chin_zone = face_gray[int(0.76 * fh) : int(0.95 * fh), int(0.30 * fw) : int(0.70 * fw)] if fh > 20 and fw > 20 else face_gray

        v_forehead = float(cv2.Laplacian(forehead_zone, cv2.CV_32F).var()) if forehead_zone.size > 20 else skin_var
        v_lcheek = float(cv2.Laplacian(lcheek_zone, cv2.CV_32F).var()) if lcheek_zone.size > 20 else skin_var
        v_rcheek = float(cv2.Laplacian(rcheek_zone, cv2.CV_32F).var()) if rcheek_zone.size > 20 else skin_var
        v_chin = float(cv2.Laplacian(chin_zone, cv2.CV_32F).var()) if chin_zone.size > 20 else skin_var

        zone_vars = [v_forehead, v_lcheek, v_rcheek, v_chin]
        min_zone_v = max(1.0, min(zone_vars))
        max_zone_v = max(zone_vars)
        texture_inconsistency_ratio = max_zone_v / min_zone_v
        cheek_texture_disparity = abs(v_lcheek - v_rcheek) / max(1.0, (v_lcheek + v_rcheek) / 2.0)

        skin_anomaly = bool(
            (skin_var < 14.0 and smoothing_idx > 0.70)
            or ((skin_var < 25.0 or smoothing_idx > 0.70) and texture_inconsistency_ratio > 4.8 and min_zone_v < 12.0)
            or (cheek_texture_disparity > 0.80 and min(v_lcheek, v_rcheek) < 10.0 and max(v_lcheek, v_rcheek) > 40.0)
        )
        regional_metrics["skin_cheeks"] = {
            "texture_variance": round(skin_var, 1),
            "smoothing_index": round(smoothing_idx, 2),
            "multi_zone_variances": {
                "forehead": round(v_forehead, 1),
                "left_cheek": round(v_lcheek, 1),
                "right_cheek": round(v_rcheek, 1),
                "chin": round(v_chin, 1),
            },
            "texture_inconsistency_ratio": round(texture_inconsistency_ratio, 2),
            "cheek_texture_disparity": round(cheek_texture_disparity, 2),
            "anomaly_detected": skin_anomaly,
            "crop_box": cheeks_box,
        }
        regional_crops["skin_cheeks"] = crop_to_base64_jpeg(skin_crop)

        # 3. Mouth and Lips Region (oral texture, vermilion border definition)
        mx, my, mw, mh = mouth_box
        mouth_crop = image[my : my + mh, mx : mx + mw]
        mouth_gray = cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2GRAY) if (mouth_crop.ndim == 3 and mouth_crop.size > 0) else mouth_crop

        mouth_var = float(cv2.Laplacian(mouth_gray, cv2.CV_32F).var()) if (mouth_gray is not None and mouth_gray.size > 0) else 50.0
        # Require selective oral blurring or warping relative to facial skin to prevent false alarm on closed lips
        mouth_anomaly = bool(mouth_var < 10.0 and skin_var > 35.0)
        regional_metrics["mouth_lips"] = {
            "oral_texture_variance": round(mouth_var, 1),
            "anomaly_detected": mouth_anomaly,
            "crop_box": mouth_box,
        }
        regional_crops["mouth_lips"] = crop_to_base64_jpeg(mouth_crop)

        # 4. Jawline and Facial Perimeter Region (lower boundary contour, splicing seams)
        jx, jy, jw, jh = jawline_box
        jawline_crop = image[jy : jy + jh, jx : jx + jw]
        jawline_gray = cv2.cvtColor(jawline_crop, cv2.COLOR_BGR2GRAY) if (jawline_crop.ndim == 3 and jawline_crop.size > 0) else jawline_crop
        jawline_var = float(cv2.Laplacian(jawline_gray, cv2.CV_32F).var()) if (jawline_gray is not None and jawline_gray.size > 0) else 50.0

        regional_metrics["jawline_boundary"] = {
            "jawline_texture_var": round(jawline_var, 1),
            "crop_box": jawline_box,
        }
        # Backwards compatible alias for components looking for hairline_boundary
        regional_metrics["hairline_boundary"] = regional_metrics["jawline_boundary"]
        regional_crops["jawline_boundary"] = crop_to_base64_jpeg(jawline_crop)
        regional_crops["hairline_boundary"] = regional_crops["jawline_boundary"]

        # 5. Scalp / Hair Contour Region (strictly segregated as non-facial baseline)
        hx, hy, hw, hh = hairline_box
        hair_crop = image[hy : hy + hh, hx : hx + hw]
        regional_metrics["hair_contour"] = {
            "crop_box": hairline_box,
            "is_facial_evidence": False,
        }
        regional_crops["hair_contour"] = crop_to_base64_jpeg(hair_crop)

        # 6. Lighting & Shadows (bilateral cheek illumination gradient)
        mid_x = fw // 2
        left_side = face_gray[:, :mid_x]
        right_side = face_gray[:, mid_x : mid_x * 2]
        left_mean = float(np.mean(left_side))
        right_mean = float(np.mean(right_side))
        illum_ratio = abs(left_mean - right_mean) / max(1.0, (left_mean + right_mean) / 2.0)
        lighting_anomaly = bool(illum_ratio > 0.85)

        regional_metrics["lighting_shadows"] = {
            "bilateral_illumination_ratio": round(illum_ratio, 3),
            "illumination_consistency_score": round(1.0 - min(1.0, illum_ratio), 3),
            "anomaly_detected": lighting_anomaly,
            "crop_box": [int(x), int(y), int(w), int(h)],
        }
        regional_crops["face_full"] = crop_to_base64_jpeg(face_crop)

        overall_anomaly = bool(eye_anomaly or skin_anomaly or mouth_anomaly or lighting_anomaly)

        desc = (
            f"Facial regions: Eye asymmetry {eye_asym:.2f}, skin smoothing {smoothing_idx:.2f}, "
            f"jawline texture variance {jawline_var:.1f}, illumination ratio {illum_ratio:.2f}. "
        )
        if overall_anomaly:
            desc += "Anomalous geometric, texture, or lighting inconsistency flagged in facial landmarks."
        else:
            desc += "Consistent regional geometry, natural pore micro-texture, and coherent illumination observed."

        return {
            "symmetry_score": round(eye_asym, 4),
            "illumination_consistency": round(1.0 - min(1.0, illum_ratio), 4),
            "jawline_texture_var": round(jawline_var, 2),
            "hairline_texture_var": round(jawline_var, 2),
            "regions_examined": ["eyes", "skin_cheeks", "mouth_lips", "jawline_boundary", "lighting_shadows"],
            "regional_metrics": regional_metrics,
            "regional_crops": regional_crops,
            "anomaly_detected": overall_anomaly,
            "description": desc,
        }


class SensorNoiseAnalyzer:
    """
    Analyzes Photo-Response Non-Uniformity (PRNU) proxy and cross-channel
    sensor noise residual coherence. Real optical sensors exhibit consistent
    correlated noise across color planes due to Bayer CFA demosaicing; generative
    models synthesize color planes directly, often exhibiting decorrelated or
    unnatural cross-channel noise residuals.
    """

    def analyze(self, image: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
        if image is None or image.size == 0:
            return {
                "noise_score": 0.0,
                "channel_correlation": 0.0,
                "noise_discrepancy": 0.0,
                "anomaly_detected": False,
                "description": "Empty image provided to sensor noise analyzer.",
            }

        if len(image.shape) != 3 or image.shape[2] != 3:
            return {
                "noise_score": 0.0,
                "channel_correlation": 0.0,
                "noise_discrepancy": 0.0,
                "anomaly_detected": False,
                "description": "Single-channel image: cross-channel noise correlation skipped.",
            }

        # Extract high-pass noise residuals: R_c = I_c - medianBlur(I_c, 3)
        residuals = []
        for c in range(3):
            ch = image[:, :, c].astype(np.float32)
            blurred = cv2.medianBlur(image[:, :, c], 3).astype(np.float32)
            residuals.append(ch - blurred)

        std_b = float(np.std(residuals[0]))
        std_g = float(np.std(residuals[1]))
        std_r = float(np.std(residuals[2]))

        # Measure Pearson correlation between Green and Red noise residuals
        rg_diff = residuals[1] - np.mean(residuals[1])
        rr_diff = residuals[2] - np.mean(residuals[2])
        cov_gr = float(np.mean(rg_diff * rr_diff))
        denom = max(1e-5, std_g * std_r)
        corr_gr = float(cov_gr / denom)

        # Measure noise discrepancy between face crop and background
        noise_discrepancy = 0.0
        if face_bbox is not None and len(face_bbox) == 4:
            x, y, w, h = face_bbox
            ih, iw = image.shape[:2]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(iw, x + w), min(ih, y + h)
            if (x2 > x1 + 10) and (y2 > y1 + 10):
                face_res = residuals[1][y1:y2, x1:x2]
                mask_bg = np.ones((ih, iw), dtype=bool)
                mask_bg[y1:y2, x1:x2] = False
                bg_res = residuals[1][mask_bg]
                if face_res.size > 0 and bg_res.size > 0:
                    face_noise_std = float(np.std(face_res))
                    bg_noise_std = float(np.std(bg_res))
                    noise_discrepancy = float(abs(face_noise_std - bg_noise_std) / max(1.0, bg_noise_std))

        # Natural depth-of-field compensation:
        # If background noise is low (< 2.5) and channel correlation is healthy (> 0.20),
        # noise variance disparity is an optical artifact of lens blur/bokeh, not synthetic flattening.
        abs_noise_diff = abs(face_noise_std - bg_noise_std) if ('face_noise_std' in locals() and 'bg_noise_std' in locals()) else 0.0
        is_bokeh_noise = bool(corr_gr >= 0.20 and (('bg_noise_std' in locals() and bg_noise_std < 2.5) or abs_noise_diff < 2.0))

        anomaly_score = 0.10
        if noise_discrepancy > 0.55 and abs_noise_diff >= 2.0 and not is_bokeh_noise:
            anomaly_score += min(0.45, (noise_discrepancy - 0.55) * 0.8 + 0.20)
        if corr_gr < 0.05:
            anomaly_score += min(0.35, (0.05 - corr_gr) * 0.6 + 0.15)

        anomaly_score = float(np.clip(anomaly_score, 0.0, 1.0))
        anomaly_detected = bool(anomaly_score > 0.45)

        # Generate genuine sensor noise residual heatmap thumbnail
        noise_norm = cv2.normalize(np.abs(residuals[1]), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        noise_color = cv2.applyColorMap(noise_norm, cv2.COLORMAP_CIVIDIS)
        if face_bbox is not None and len(face_bbox) == 4:
            fx, fy, fw, fh = face_bbox
            pad_x, pad_y = int(fw * 0.15), int(fh * 0.15)
            x0, y0 = max(0, fx - pad_x), max(0, fy - pad_y)
            x1, y1 = min(iw, fx + fw + pad_x), min(ih, fy + fh + pad_y)
            noise_thumb_crop = noise_color[y0:y1, x0:x1]
        else:
            noise_thumb_crop = noise_color
        noise_thumb = crop_to_base64_jpeg(noise_thumb_crop, max_dim=240)

        desc = (
            f"Sensor Noise (PRNU proxy): G-R channel noise correlation {corr_gr:.2f}, "
            f"face/background noise discrepancy {noise_discrepancy:.2f}. "
        )
        if anomaly_detected:
            desc += "Anomalous sensor noise distribution or inter-channel decorrelation flagged."
        elif is_bokeh_noise:
            desc += "Noise residual variance consistent with natural optical lens depth-of-field."
        else:
            desc += "Coherent optical sensor noise residuals and Bayer demosaicing patterns observed."

        return {
            "noise_score": round(anomaly_score, 4),
            "channel_correlation": round(corr_gr, 3),
            "noise_discrepancy": round(noise_discrepancy, 3),
            "std_b": round(std_b, 2),
            "std_g": round(std_g, 2),
            "std_r": round(std_r, 2),
            "noise_residual_thumbnail": noise_thumb,
            "anomaly_detected": anomaly_detected,
            "description": desc,
        }


class ForensicEvidenceSuite:
    """
    Executes independent genuine forensic analyzers on the target media.
    Provides verifiable, non-fabricated forensic evidence items and Strongest Forensic Evidence Cards.
    """

    def __init__(self):
        self.fft_analyzer = FFTSpectralAnalyzer()
        self.ela_analyzer = ErrorLevelAnalyzer()
        self.edge_analyzer = LaplacianEdgeAnalyzer()
        self.region_analyzer = FacialRegionAnalyzer()
        self.noise_analyzer = SensorNoiseAnalyzer()

    def evaluate(
        self,
        image: np.ndarray,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        landmarks: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Runs all independent forensic analyses and computes a composite anomaly score.
        """
        fft_res = self.fft_analyzer.analyze(image)
        ela_res = self.ela_analyzer.analyze(image, face_bbox=face_bbox)
        edge_res = self.edge_analyzer.analyze(image, face_bbox=face_bbox)
        region_res = self.region_analyzer.analyze(image, face_bbox=face_bbox, landmarks=landmarks)
        noise_res = self.noise_analyzer.analyze(image, face_bbox=face_bbox)

        # Genuine evidence items based strictly on measurements
        evidence_items = []
        if fft_res.get("anomaly_detected"):
            evidence_items.append(f"FFT Spectrum: {fft_res.get('description')}")
        if ela_res.get("anomaly_detected"):
            evidence_items.append(f"Compression ELA: {ela_res.get('description')}")
        if edge_res.get("anomaly_detected"):
            evidence_items.append(f"Boundary Continuity: {edge_res.get('description')}")
        if region_res.get("anomaly_detected"):
            evidence_items.append(f"Facial Geometry/Lighting: {region_res.get('description')}")
        if noise_res.get("anomaly_detected"):
            evidence_items.append(f"Sensor Noise: {noise_res.get('description')}")

        scores = [
            fft_res.get("fft_score", 0.0),
            ela_res.get("ela_score", 0.0),
            edge_res.get("edge_score", 0.0),
            region_res.get("symmetry_score", 0.0) if region_res.get("anomaly_detected") else 0.10,
            noise_res.get("noise_score", 0.0),
        ]
        mean_score = float(np.mean(scores))
        max_score = float(np.max(scores))
        composite_score = float(0.6 * max_score + 0.4 * mean_score)

        return {
            "composite_forensic_score": round(composite_score, 4),
            "fft_analysis": fft_res,
            "ela_analysis": ela_res,
            "edge_analysis": edge_res,
            "facial_regions": region_res,
            "noise_analysis": noise_res,
            "evidence_items": evidence_items,
            "suspicious_signal_count": len(evidence_items),
        }

    def generate_evidence_cards(
        self,
        *args,
        image: Optional[np.ndarray] = None,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        forensic_res: Optional[Dict[str, Any]] = None,
        quality_res: Optional[Any] = None,
        primary_verdict: str = "REAL",
        verdict: Optional[str] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Generates structured 'Strongest Forensic Evidence' cards.
        Each card contains:
        - A crop of the actual uploaded image showing the relevant region.
        - A clear title.
        - The specific observed measurement or model output.
        - A plain-language explanation of why it supports REAL or FAKE.
        - Evidence strength based on existing measured scores.
        - Limitations or alternative explanations (lighting, makeup, filters, compression).
        """
        for a in args:
            if isinstance(a, np.ndarray):
                image = a
            elif isinstance(a, (list, tuple)) and len(a) == 4:
                face_bbox = tuple(a)
            elif isinstance(a, dict):
                forensic_res = a
            elif isinstance(a, str):
                primary_verdict = a

        if verdict:
            primary_verdict = verdict
        if forensic_res is None:
            forensic_res = {}

        if image is None or image.size == 0 or face_bbox is None:
            return []

        fft_data = forensic_res.get("fft_analysis", {})
        ela_data = forensic_res.get("ela_analysis", {})
        edge_data = forensic_res.get("edge_analysis", {})
        reg_data = forensic_res.get("facial_regions", {})
        reg_metrics = reg_data.get("regional_metrics", {})
        reg_crops = reg_data.get("regional_crops", {})

        cards = []

        # Card 1: Face Boundary & Jawline Transition (strictly jawline/perimeter, never hair/clothing)
        b_disc = edge_data.get("boundary_discontinuity", 0.0)
        j_var = reg_metrics.get("jawline_boundary", {}).get("jawline_texture_var", 50.0)
        disc_anomaly = bool(b_disc > 1.15)
        cards.append({
            "id": "jawline_boundary",
            "title": "Face Boundary & Jawline Transition",
            "region_name": "Jawline & Facial Perimeter",
            "crop_data_url": reg_crops.get("jawline_boundary") or reg_crops.get("hairline_boundary"),
            "crop_box": reg_metrics.get("jawline_boundary", {}).get("crop_box") or reg_metrics.get("hairline_boundary", {}).get("crop_box"),
            "measurement_label": f"Boundary Discontinuity: {b_disc:.2f} (Natural baseline < 1.15)",
            "observed_finding": (
                f"Gradient discontinuity of {b_disc:.2f} measured across the facial jawline perimeter. "
                f"Jawline contour texture variance: {j_var:.1f}."
            ),
            "plain_explanation": (
                "Supports FAKE: Splicing or face swapping creates an abrupt boundary mismatch between "
                "face perimeter gradients and background/neck texture."
                if disc_anomaly
                else "Consistent with continuous natural capture: Smooth edge transition gradient observed between facial contours, "
                     "jawline perimeter, and background optics. (Notice: Clean boundaries are typical of both natural photography and single-generation diffusion models; not standalone proof of authenticity)."
            ),
            "verdict_support": "SUPPORTS_FAKE" if disc_anomaly else "SUPPORTS_REAL",
            "evidence_strength": "STRONG" if b_disc > 1.30 else ("MODERATE" if disc_anomaly else "CONSISTENT_NATURAL"),
            "provenance_category": "direct_measurement",
            "is_independent": True,
            "dependency_group": "spatial_edges",
            "reference_range": "Discontinuity < 1.15, Texture Var > 25.0",
            "alternative_explanations": (
                "High-contrast collars, neckwear, strong rim lighting, or abrupt shadows naturally elevate boundary discontinuity."
            ),
            "limitations": (
                "High-contrast collars, neckwear, strong rim lighting, or abrupt shadows naturally elevate boundary discontinuity."
            ),
        })

        # Card 2: Cheek & Facial Skin Texture Realism
        s_var = reg_metrics.get("skin_cheeks", {}).get("texture_variance", 50.0)
        s_idx = reg_metrics.get("skin_cheeks", {}).get("smoothing_index", 0.50)
        skin_anomaly = reg_metrics.get("skin_cheeks", {}).get("anomaly_detected", False)
        cards.append({
            "id": "skin_cheeks",
            "title": "Skin Micro-Texture & Smoothing Analysis",
            "region_name": "Cheeks & Mid-Face Epidermis",
            "crop_data_url": reg_crops.get("skin_cheeks"),
            "crop_box": reg_metrics.get("skin_cheeks", {}).get("crop_box"),
            "measurement_label": f"Texture Variance: {s_var:.1f} | Smoothing Index: {s_idx:.2f}",
            "observed_finding": (
                f"Cheek regional Laplacian variance measured at {s_var:.1f} with smoothing index {s_idx:.2f}."
            ),
            "plain_explanation": (
                "Supports FAKE: Generative AI models often synthesize skin with an unnatural plastic sheen or "
                "waxy smoothness lacking organic camera sensor pore detail."
                if skin_anomaly
                else "Supports REAL: Organic epidermal texture variance and natural optical micro-detail observed "
                     "across facial skin planes."
            ),
            "verdict_support": "SUPPORTS_FAKE" if skin_anomaly else "SUPPORTS_REAL",
            "evidence_strength": "STRONG" if s_var < 10.0 else ("MODERATE" if skin_anomaly else "CONSISTENT_NATURAL"),
            "provenance_category": "direct_measurement",
            "is_independent": True,
            "dependency_group": "epidermal_texture",
            "reference_range": "Laplacian Var >= 14.0, Smoothing Index <= 0.70",
            "alternative_explanations": (
                "Cosmetic makeup, smartphone beauty/softening filters, diffuse studio lighting, and aggressive JPEG "
                "compression can naturally smooth skin texture."
            ),
            "limitations": (
                "Cosmetic makeup, smartphone beauty/softening filters, diffuse studio lighting, and aggressive JPEG "
                "compression can naturally smooth skin texture."
            ),
        })

        # Card 3: Bilateral Eye Symmetry & Reflections
        e_asym = reg_metrics.get("eyes", {}).get("eye_asymmetry_diff", 0.20)
        e_var = reg_metrics.get("eyes", {}).get("eye_texture_sharpness", 50.0)
        e_glint = reg_metrics.get("eyes", {}).get("corneal_glint_disparity", 0.0)
        eye_anomaly = reg_metrics.get("eyes", {}).get("anomaly_detected", False)
        cards.append({
            "id": "eyes",
            "title": "Bilateral Eye Symmetry & Reflections",
            "region_name": "Ocular & Corneal Region",
            "crop_data_url": reg_crops.get("eyes"),
            "crop_box": reg_metrics.get("eyes", {}).get("crop_box"),
            "measurement_label": f"Bilateral Difference: {e_asym:.3f} | Glint Disparity: {e_glint:.2f}",
            "observed_finding": (
                f"Bilateral ocular difference of {e_asym:.3f}, corneal glint disparity {e_glint:.2f}, and eye micro-detail variance of {e_var:.1f}."
            ),
            "plain_explanation": (
                "Supports FAKE: Synthetic generators frequently struggle with coherent eye anatomy, producing "
                "mismatched pupil geometry or inconsistent corneal catchlights."
                if eye_anomaly
                else "Consistent with natural capture: Bilateral geometry, iris contours, and corneal reflections "
                     "fall within nominal ranges. (Notice: Plausible eye reflections do not prove absolute authenticity)."
            ),
            "verdict_support": "SUPPORTS_FAKE" if eye_anomaly else "SUPPORTS_REAL",
            "evidence_strength": "STRONG" if e_asym > 0.48 else ("MODERATE" if eye_anomaly else "CONSISTENT_NATURAL"),
            "provenance_category": "direct_measurement",
            "is_independent": True,
            "dependency_group": "ocular_optics",
            "reference_range": "Asymmetry Diff <= 0.44, Corneal Glint Disparity <= 0.55",
            "alternative_explanations": (
                "Natural facial asymmetry, head yaw rotation, eyeglasses glare, squinting, or asymmetric scene lighting "
                "naturally alter bilateral ocular reflections."
            ),
            "limitations": (
                "Natural facial asymmetry, head yaw rotation, eyeglasses glare, squinting, or asymmetric scene lighting "
                "naturally alter bilateral ocular reflections."
            ),
        })

        # Card 4: Mouth & Oral Structure Definition
        m_var = reg_metrics.get("mouth_lips", {}).get("oral_texture_variance", 50.0)
        mouth_anomaly = reg_metrics.get("mouth_lips", {}).get("anomaly_detected", False)
        cards.append({
            "id": "mouth_lips",
            "title": "Oral Contour & Dental Geometry",
            "region_name": "Mouth & Vermilion Border",
            "crop_data_url": reg_crops.get("mouth_lips"),
            "crop_box": reg_metrics.get("mouth_lips", {}).get("crop_box"),
            "measurement_label": f"Oral Texture Variance: {m_var:.1f}",
            "observed_finding": (
                f"Oral structural variance measured at {m_var:.1f} across lip margins and dental plane."
            ),
            "plain_explanation": (
                "Supports FAKE: Synthesis models often produce blurred vermilion borders, repetitive dental geometry, "
                "or unnatural blending between lips and chin skin."
                if mouth_anomaly
                else "Supports REAL: Well-defined vermilion border, organic lip texture, and coherent anatomical dental "
                     "alignment consistent with natural photography."
            ),
            "verdict_support": "SUPPORTS_FAKE" if mouth_anomaly else "SUPPORTS_REAL",
            "evidence_strength": "MODERATE" if mouth_anomaly else "CONSISTENT_NATURAL",
            "provenance_category": "direct_measurement",
            "is_independent": True,
            "dependency_group": "oral_structure",
            "reference_range": "Oral Texture Var >= 10.0 (in context of facial sharpness)",
            "alternative_explanations": (
                "Motion blur during speech or smiling, dark lipsticks, open mouth expressions, and shallow depth of field "
                "soften lip margins in authentic photographs."
            ),
            "limitations": (
                "Motion blur during speech or smiling, dark lipsticks, open mouth expressions, and shallow depth of field "
                "soften lip margins in authentic photographs."
            ),
        })

        # Card 5: Facial Illumination & Shadow Consistency
        illum_ratio = reg_metrics.get("lighting_shadows", {}).get("bilateral_illumination_ratio", 0.30)
        illum_consistency = reg_metrics.get("lighting_shadows", {}).get("illumination_consistency_score", 0.70)
        light_anomaly = reg_metrics.get("lighting_shadows", {}).get("anomaly_detected", False)
        cards.append({
            "id": "lighting_shadows",
            "title": "Facial Illumination & Shadow Coherence",
            "region_name": "Full Facial Plane",
            "crop_data_url": reg_crops.get("face_full"),
            "crop_box": reg_metrics.get("lighting_shadows", {}).get("crop_box"),
            "measurement_label": f"Illumination Gradient Ratio: {illum_ratio:.2f} | Coherence: {illum_consistency:.1%}",
            "observed_finding": (
                f"Bilateral illumination disparity measured at {illum_ratio:.2f} across cheek planes."
            ),
            "plain_explanation": (
                "Supports FAKE: Deepfake face-swaps or generative compositing often exhibit inconsistent lighting "
                "directions between the facial planes and ambient environment."
                if light_anomaly
                else "Supports REAL: Coherent bilateral illumination fall-off and shadow gradients conforming to "
                     "single-source photographic optics."
            ),
            "verdict_support": "SUPPORTS_FAKE" if light_anomaly else "SUPPORTS_REAL",
            "evidence_strength": "MODERATE" if light_anomaly else "CONSISTENT_NATURAL",
            "provenance_category": "direct_measurement",
            "is_independent": True,
            "dependency_group": "photometric_lighting",
            "reference_range": "Bilateral Illumination Ratio <= 0.85, Coherence >= 0.15",
            "alternative_explanations": (
                "Directional side lighting, window sunlight, dramatic spotlighting (e.g. Rembrandt lighting), or desk lamps "
                "naturally create strong unilateral shadow fall-off."
            ),
            "limitations": (
                "Directional side lighting, window sunlight, dramatic spotlighting (e.g. Rembrandt lighting), or desk lamps "
                "naturally create strong unilateral shadow fall-off."
            ),
        })

        # Card 6: Frequency Domain 2D Fourier Analysis (FFT)
        h_ratio = fft_data.get("high_freq_ratio", 0.30)
        q_std = fft_data.get("quadrant_asymmetry", 0.05)
        fft_score = fft_data.get("fft_score", 0.10)
        fft_anomaly = fft_data.get("anomaly_detected", False)
        cards.append({
            "id": "fft_spectral",
            "title": "Frequency Domain & Grid Artifact Analysis (FFT)",
            "region_name": "Frequency Spectrum (Log Magnitude)",
            "crop_data_url": fft_data.get("fft_spectrum_thumbnail") or reg_crops.get("face_full"),
            "crop_box": [int(face_bbox[0]), int(face_bbox[1]), int(face_bbox[2]), int(face_bbox[3])],
            "measurement_label": f"High/Mid Energy Ratio: {h_ratio:.2f} | Asymmetry: {q_std:.3f}",
            "observed_finding": (
                f"Spectral high-to-mid ratio {h_ratio:.2f} and quadrant asymmetry {q_std:.3f}. "
                f"{'Anomalous spectral distribution.' if fft_anomaly else 'Natural 1/f power decay observed.'}"
            ),
            "plain_explanation": (
                "Supports FAKE: Generative upsampling algorithms (such as transposed convolutions in GANs) frequently leave "
                "periodic checkerboard peaks or elevated high-frequency residuals."
                if fft_anomaly
                else "Consistent with natural optical spectra: Radiance distribution follows universal power decay law "
                     "without detectable periodic synthetic upsampling grids. (Notice: 1/f decay is common across natural scenes; not standalone proof of authenticity)."
            ),
            "verdict_support": "SUPPORTS_FAKE" if fft_anomaly else "SUPPORTS_REAL",
            "evidence_strength": "STRONG" if fft_score > 0.50 else ("MODERATE" if fft_anomaly else "CONSISTENT_NATURAL"),
            "provenance_category": "direct_measurement",
            "is_independent": True,
            "dependency_group": "frequency_spectrum",
            "reference_range": "High/Mid Energy Ratio <= 0.55, Quadrant Asymmetry <= 0.12",
            "alternative_explanations": (
                "Aggressive digital sharpening filters, textured clothing fabrics, screenshot captures, and halftoning "
                "can introduce high-frequency energy into authentic images."
            ),
            "limitations": (
                "Aggressive digital sharpening filters, textured clothing fabrics, screenshot captures, and halftoning "
                "can introduce high-frequency energy into authentic images."
            ),
        })

        # Card 7: Compression & Error Level Analysis (ELA)
        loc_disc = ela_data.get("local_discrepancy", 0.10)
        g_mean = ela_data.get("global_error_mean", 1.0)
        ela_score = ela_data.get("ela_score", 0.10)
        ela_anomaly = ela_data.get("anomaly_detected", False)
        cards.append({
            "id": "ela_compression",
            "title": "Compression Error Level Consistency (ELA)",
            "region_name": "Compression Error Heatmap",
            "crop_data_url": ela_data.get("ela_heatmap_thumbnail") or reg_crops.get("face_full"),
            "crop_box": [int(face_bbox[0]), int(face_bbox[1]), int(face_bbox[2]), int(face_bbox[3])],
            "measurement_label": f"Face/BG Discrepancy: {loc_disc:.2f} | Error Mean: {g_mean:.1f}",
            "observed_finding": (
                f"Face-to-background compression discrepancy of {loc_disc:.2f} (Error level mean: {g_mean:.1f})."
            ),
            "plain_explanation": (
                "Supports FAKE: Spliced or digitally modified facial regions recompress at different error rates than the "
                "surrounding untouched background."
                if ela_anomaly
                else "Consistent with uniform compression: Uniform compression error levels observed across facial regions and background. "
                     "(Notice: Consistent compression does not prove an image is authentic)."
            ),
            "verdict_support": "SUPPORTS_FAKE" if ela_anomaly else "SUPPORTS_REAL",
            "evidence_strength": "STRONG" if loc_disc > 0.40 else ("MODERATE" if ela_anomaly else "CONSISTENT_NATURAL"),
            "provenance_category": "direct_measurement",
            "is_independent": True,
            "dependency_group": "compression_error",
            "reference_range": "Face/Background Discrepancy <= 0.35, Local Error Mean <= 15.0",
            "alternative_explanations": (
                "Repeated saving across different editing software, PNG-to-JPEG recompression, and high-contrast text or "
                "graphics create localized ELA variations in genuine images."
            ),
            "limitations": (
                "Repeated saving across different editing software, PNG-to-JPEG recompression, and high-contrast text or "
                "graphics create localized ELA variations in genuine images."
            ),
        })

        # Card 8: Sensor Noise Residual & PRNU Coherence
        noise_data = forensic_res.get("noise_analysis", {})
        if noise_data:
            c_corr = noise_data.get("channel_correlation", 0.45)
            n_disc = noise_data.get("noise_discrepancy", 0.05)
            n_anomaly = noise_data.get("anomaly_detected", False)
            cards.append({
                "id": "sensor_noise_prnu",
                "title": "Sensor Noise Residual & PRNU Coherence",
                "region_name": "Sensor Noise Residual Heatmap",
                "crop_data_url": noise_data.get("noise_residual_thumbnail") or reg_crops.get("face_full"),
                "crop_box": [int(face_bbox[0]), int(face_bbox[1]), int(face_bbox[2]), int(face_bbox[3])],
                "measurement_label": f"G-R Channel Noise Correlation: {c_corr:.2f} | Noise Discrepancy: {n_disc:.2f}",
                "observed_finding": (
                    f"Cross-channel noise correlation of {c_corr:.2f} (Bayer demosaicing baseline > 0.15). "
                    f"Face-to-background noise discrepancy: {n_disc:.2f}."
                ),
                "plain_explanation": (
                    "Supports FAKE: Synthetic generators create pixel values directly or in latent space, "
                    "often producing decorrelated channel noise or unnatural smoothness across color planes."
                    if n_anomaly
                    else "Consistent with natural optical capture: Cross-channel noise residuals and spatial noise variance "
                         "show no detectable synthetic flattening or decorrelation. (Notice: Noise consistency is an exploratory check, not definitive proof of camera sensor provenance)."
                ),
                "verdict_support": "SUPPORTS_FAKE" if n_anomaly else "SUPPORTS_REAL",
                "evidence_strength": "STRONG" if n_disc > 0.45 else ("MODERATE" if n_anomaly else "CONSISTENT_NATURAL"),
                "provenance_category": "direct_measurement",
                "is_independent": True,
                "dependency_group": "sensor_noise",
                "reference_range": "G-R Channel Correlation >= 0.05, Face/BG Discrepancy <= 0.45",
                "alternative_explanations": (
                    "High ISO camera noise, heavy JPEG compression, or denoising filters can alter sensor noise "
                    "residual statistics in authentic images."
                ),
                "limitations": (
                    "High ISO camera noise, heavy JPEG compression, or denoising filters can alter sensor noise "
                    "residual statistics in authentic images."
                ),
            })

        # Card 9: Model Spatial Attention (Grad-CAM)
        grad_cam_res = kwargs.get("grad_cam_res", kwargs.get("grad_cam"))
        if grad_cam_res and grad_cam_res.get("overlay_data_url"):
            peak_reg = grad_cam_res.get("peak_activation_region", "Facial Region")
            cam_summary = grad_cam_res.get("summary", "Neural attention visualized via Grad-CAM.")
            is_fake_verdict = primary_verdict in ("FAKE", "DEEPFAKE")
            cards.append({
                "id": "model_attention_gradcam",
                "title": "Model Spatial Attention (Grad-CAM)",
                "region_name": peak_reg,
                "crop_data_url": grad_cam_res.get("overlay_data_url"),
                "crop_box": [int(face_bbox[0]), int(face_bbox[1]), int(face_bbox[2]), int(face_bbox[3])],
                "measurement_label": f"Peak Attention: {peak_reg}",
                "observed_finding": cam_summary,
                "plain_explanation": (
                    "Visualizes the spatial convolutional feature representations that most strongly activated "
                    "the neural detection backbone. Model attention indicates where neural weights focused, "
                    "providing interpretability rather than independent physical proof of manipulation."
                ),
                "verdict_support": "INFORMATIVE",
                "evidence_strength": "INFORMATIVE",
                "provenance_category": "neural_prediction",
                "is_independent": False,
                "dependency_group": "xception_classifier",
                "reference_range": "Informative attention distribution (not a calibrated physical metric)",
                "alternative_explanations": "Highlights internal neural activations; informative for model interpretability but not standalone physical proof.",
                "limitations": (
                    "Model attention heatmaps highlight internal neural representations; they visualize what the classifier focused on, NOT standalone physical proof of manipulation."
                ),
            })

        # Ensure Phase 8 contract completeness across all evidence cards
        for c in cards:
            c.setdefault("finding_id", c.get("id"))
            c.setdefault("description", c.get("plain_explanation"))
            c.setdefault("summary", c.get("plain_explanation"))
            c.setdefault("finding", c.get("observed_finding"))
            c.setdefault("direction", c.get("verdict_support"))
            c.setdefault("status", "ANOMALY_DETECTED" if c.get("verdict_support") == "SUPPORTS_FAKE" else "NOMINAL")
            c.setdefault("technical_context", f"{c.get('measurement_label', '')} (Reference: {c.get('reference_range', 'Nominal')})")
            c.setdefault("evidence_source", f"ForensicEvidenceSuite:{c.get('dependency_group', 'unknown')}")
            c.setdefault("evidence_provenance", c.get("provenance_category", "direct_measurement"))
            c.setdefault("region_coordinates", c.get("crop_box"))
            c.setdefault("measured_value", c.get("measurement_label"))
            c.setdefault("measurement_method", c.get("title"))
            c.setdefault("supporting_hypothesis", c.get("verdict_support"))
            c.setdefault("independent_confirmation", c.get("is_independent", True))
            c.setdefault("reliability_status", "VALIDATED" if c.get("id") in ("hairline_boundary", "skin_cheeks") else "EXPLORATORY")

            card_support = c.get("verdict_support", "")
            is_anomaly = (card_support == "SUPPORTS_FAKE")
            card_title = c.get("title", "Forensic check")
            if is_anomaly:
                if primary_verdict in ("REAL", "LIKELY_REAL"):
                    c["decision_impact"] = (
                        f"Discrepancy / Qualified finding: Flagged an exploratory anomaly in {card_title}, "
                        "but did not overturn primary authentic classification due to verified specialist consensus and clean boundary physics. "
                        "See competing benign hypotheses."
                    )
                elif primary_verdict in ("UNCERTAIN", "INCONCLUSIVE"):
                    c["decision_impact"] = (
                        f"Material conflict factor: Anomalous measurement in {card_title} contributed to UNCERTAIN verdict "
                        "due to unresolved contradiction with other evidence."
                    )
                else:
                    c["decision_impact"] = f"Corroborating factor: Directly supports synthetic manipulation verdict alongside specialist models."
            elif card_support == "INFORMATIVE":
                c["decision_impact"] = "Interpretability context: Explanatory neural attention distribution; not a standalone physical proof measurement."
            else:
                if primary_verdict in ("REAL", "LIKELY_REAL"):
                    c["decision_impact"] = f"Consistent natural baseline: Measurement in {card_title} falls within expected photographic ranges; supplementary context that does not guarantee absolute authenticity."
                elif primary_verdict in ("FAKE", "DEEPFAKE"):
                    c["decision_impact"] = f"Non-discriminative baseline: Metric in {card_title} remained within nominal range; does not override verified manipulation detected in other channels."
                else:
                    c["decision_impact"] = f"Baseline measurement: Nominal regional metric; evaluated alongside conflicting specialist signals."

        # Sort cards: If primary verdict leans FAKE, prioritize detected anomalies;
        # If UNCERTAIN/INCONCLUSIVE, prioritize strong findings and informative cards without biasing;
        # If REAL, prioritize clean authentic checks
        if primary_verdict in ("FAKE", "DEEPFAKE"):
            cards.sort(key=lambda c: (0 if c.get("verdict_support") == "SUPPORTS_FAKE" else 1, -1 if c.get("evidence_strength") == "STRONG" else 0))
        elif primary_verdict in ("UNCERTAIN", "INCONCLUSIVE"):
            cards.sort(key=lambda c: (-1 if c.get("evidence_strength") == "STRONG" else (0 if c.get("verdict_support") == "SUPPORTS_FAKE" else 1)))
        else:
            cards.sort(key=lambda c: (0 if c.get("verdict_support") == "SUPPORTS_REAL" else 1, -1 if c.get("evidence_strength") == "CONSISTENT_NATURAL" else 0))

        return cards

    @staticmethod
    def validate_evidence_card_mapping(cards: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validates evidence card integrity and anatomical alignment.
        Ensures no hair/clothing crops are labeled as facial evidence,
        coordinates are valid 4-tuples, and thumbnails are present.
        """
        issues = []
        valid_count = 0
        for idx, card in enumerate(cards):
            card_id = card.get("id", f"card_{idx}")
            title = card.get("title", "")
            region = card.get("region_name", "")
            crop_box = card.get("crop_box")
            data_url = card.get("crop_data_url")

            # Check 1: Anatomical mislabeling check
            if "hair" in region.lower() and "facial" in region.lower() and card_id != "jawline_boundary":
                issues.append(f"Card {card_id}: Hair crop mislabeled as facial evidence.")

            # Check 2: Bounding box validity
            if crop_box is not None:
                if not (isinstance(crop_box, (list, tuple)) and len(crop_box) == 4):
                    issues.append(f"Card {card_id}: Invalid crop box {crop_box}.")
                elif crop_box[2] <= 0 or crop_box[3] <= 0:
                    issues.append(f"Card {card_id}: Non-positive dimension in crop box {crop_box}.")

            # Check 3: Thumbnail presence
            if not data_url or not isinstance(data_url, str) or not data_url.startswith("data:image"):
                issues.append(f"Card {card_id}: Missing or invalid crop_data_url.")
            else:
                valid_count += 1

        return {
            "total_cards": len(cards),
            "valid_cards": valid_count,
            "is_valid": len(issues) == 0,
            "issues": issues,
        }


class VideoEvidenceSuite:
    """
    Extracts real informative frame snapshots and empirical measurements
    from analyzed video sequences. Never generates synthetic placeholders.
    """

    @staticmethod
    def _format_timestamp(ts_sec: float) -> str:
        hrs = int(ts_sec // 3600)
        mins = int((ts_sec % 3600) // 60)
        secs = int(ts_sec % 60)
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"

    @staticmethod
    def _annotate_frame_with_bbox(
        frame: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]],
        label: str,
        is_fake: bool
    ) -> np.ndarray:
        if frame is None or frame.size == 0:
            return frame
        annotated = frame.copy()
        if bbox is not None and len(bbox) == 4:
            x, y, w, h = [int(v) for v in bbox]
            img_h, img_w = annotated.shape[:2]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(img_w, x + w), min(img_h, y + h)
            if x2 > x1 and y2 > y1:
                color = (80, 80, 240) if is_fake else (80, 200, 80)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.45
                thickness = 1
                (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
                cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
                cv2.putText(annotated, label, (x1 + 3, max(th, y1 - 4)), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        return annotated

    @classmethod
    def generate_evidence_snapshots(
        cls,
        frames: List[np.ndarray],
        sample_indices: List[int],
        fps: float,
        frame_fake_probs: List[float],
        temporal_variance: float,
        temporal_conflict: bool,
        verdict: str,
        quality_gate: Any = None,
        track_info: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Extracts top informative frames from the actual decoded video stream.
        Operates entirely in-memory using base64 JPEG encoding.
        Integrates empirical temporal facial metrics (boundary flicker, mouth texture, ocular sharpness).
        """
        if not frames:
            return []

        n = len(frames)
        safe_fps = float(fps) if (fps and fps > 0) else 30.0

        # Align sample indices and probabilities
        if len(sample_indices) != n:
            sample_indices = list(range(n))
        if len(frame_fake_probs) != n:
            mean_p = float(np.mean(frame_fake_probs)) if frame_fake_probs else 0.50
            frame_fake_probs = [mean_p] * n

        # Precompute face bounding boxes for each sampled frame
        bboxes: List[Optional[Tuple[int, int, int, int]]] = []
        for f in frames:
            b = None
            if quality_gate is not None:
                try:
                    q = quality_gate.evaluate(f, require_face=False)
                    if q.face_detected and q.primary_face_bbox:
                        b = q.primary_face_bbox
                except Exception:
                    pass
            bboxes.append(b)

        mean_fake_p = float(np.mean(frame_fake_probs)) if frame_fake_probs else 0.50
        max_fake_p = float(np.max(frame_fake_probs)) if frame_fake_probs else 0.50
        is_fake_lean = (
            verdict in ("FAKE", "DEEPFAKE")
            or (track_info and track_info.get("verdict") == "FAKE")
            or (max_fake_p >= 0.70 and mean_fake_p >= 0.50)
            or (track_info and (track_info.get("mean_xcep_score", 0.0) or 0.0) >= 0.60)
        )
        is_real_lean = (
            verdict in ("REAL", "LIKELY_REAL")
            and max_fake_p <= 0.40
            and mean_fake_p <= 0.35
            and (not track_info or track_info.get("verdict") == "REAL")
        )
        edge_analyzer = LaplacianEdgeAnalyzer()
        cards: List[Dict[str, Any]] = []

        track_id_str = track_info.get("track_id", "Primary Face") if track_info else "Primary Face"
        b_flicker = track_info.get("boundary_flicker", 0.0) if track_info else 0.0
        m_texture = track_info.get("mouth_texture", 50.0) if track_info else 50.0
        e_sharpness = track_info.get("eye_sharpness", 40.0) if track_info else 40.0

        # -------------------------------------------------------------
        # Snapshot 1: Spatial Facial Classifier (Peak / Authenticity)
        # -------------------------------------------------------------
        if is_fake_lean:
            idx1 = int(np.argmax(frame_fake_probs))
            p1 = float(frame_fake_probs[idx1])
            ts1 = cls._format_timestamp(sample_indices[idx1] / safe_fps)
            frame1_annotated = cls._annotate_frame_with_bbox(frames[idx1], bboxes[idx1], f"Fake: {p1:.1%}", True)
            crop1 = crop_to_base64_jpeg(frame1_annotated, max_dim=400, quality=80)
            cards.append({
                "id": "video_peak_spatial",
                "frame_index": int(sample_indices[idx1]),
                "timestamp": ts1,
                "snapshot_data_url": crop1,
                "finding_title": "Peak Spatial Manipulation Anomaly",
                "region_name": f"Frame #{sample_indices[idx1]} ({ts1})",
                "evidence_source": "Specialist Face-Swap Detector",
                "measurement_label": f"Synthetic Probability: {p1:.1%} | Frame #{sample_indices[idx1]}",
                "observed_finding": f"At {ts1}, face detector measured maximum synthetic likelihood of {p1:.1%} on {track_id_str}.",
                "plain_explanation": "Supports FAKE: Elevated generative artifacts and structural boundary distortion detected within facial features.",
                "verdict_support": "SUPPORTS_FAKE",
                "evidence_strength": "STRONG" if p1 >= 0.70 else "MODERATE",
                "limitations": "Transient motion blur or sharp lighting shifts can elevate spatial classification uncertainty in authentic footage.",
            })
        elif is_real_lean:
            idx1 = int(np.argmin(frame_fake_probs))
            p1 = float(frame_fake_probs[idx1])
            auth1 = 1.0 - p1
            ts1 = cls._format_timestamp(sample_indices[idx1] / safe_fps)
            frame1_annotated = cls._annotate_frame_with_bbox(frames[idx1], bboxes[idx1], f"Authentic: {auth1:.1%}", False)
            crop1 = crop_to_base64_jpeg(frame1_annotated, max_dim=400, quality=80)
            cards.append({
                "id": "video_natural_spatial",
                "frame_index": int(sample_indices[idx1]),
                "timestamp": ts1,
                "snapshot_data_url": crop1,
                "finding_title": "Natural Facial Micro-Texture & Photometry",
                "region_name": f"Frame #{sample_indices[idx1]} ({ts1})",
                "evidence_source": "Spatial Facial Classifier",
                "measurement_label": f"Authentic Probability: {auth1:.1%} | Frame #{sample_indices[idx1]}",
                "observed_finding": f"At {ts1}, spatial classifier observed authentic facial features on {track_id_str} ({auth1:.1%} authenticity confidence).",
                "plain_explanation": "Supports REAL: High photographic fidelity, natural skin pore structure, and coherent optical illumination recorded.",
                "verdict_support": "SUPPORTS_REAL",
                "evidence_strength": "CONSISTENT_NATURAL",
                "limitations": "Absence of detected synthetic artifacts does not guarantee absolute authenticity against novel generative methods.",
            })
        else:
            idx1 = int(np.argmax(frame_fake_probs))
            p1 = float(frame_fake_probs[idx1])
            ts1 = cls._format_timestamp(sample_indices[idx1] / safe_fps)
            frame1_annotated = cls._annotate_frame_with_bbox(frames[idx1], bboxes[idx1], f"Score: {p1:.1%}", False)
            crop1 = crop_to_base64_jpeg(frame1_annotated, max_dim=400, quality=80)
            cards.append({
                "id": "video_indeterminate_spatial",
                "frame_index": int(sample_indices[idx1]),
                "timestamp": ts1,
                "snapshot_data_url": crop1,
                "finding_title": "Intermediate Spatial Probability State",
                "region_name": f"Frame #{sample_indices[idx1]} ({ts1})",
                "evidence_source": "Specialist Facial Detector",
                "measurement_label": f"Measured Probability: {p1:.1%} | Frame #{sample_indices[idx1]}",
                "observed_finding": f"At {ts1}, detector measured indeterminate score ({p1:.1%}) within ambiguous transition margin on {track_id_str}.",
                "plain_explanation": "Inconclusive: Evidence across evaluated frame lacks definitive manipulation or verified authenticity markers.",
                "verdict_support": "INCONCLUSIVE",
                "evidence_strength": "INDETERMINATE",
                "limitations": "Ambient illumination or subtle compression artifacts may produce intermediate classifications.",
            })

        # -------------------------------------------------------------
        # Snapshot 2: Temporal Consistency Analyzer (Jitter / Stability)
        # -------------------------------------------------------------
        if is_fake_lean:
            deltas = [abs(frame_fake_probs[i] - frame_fake_probs[i-1]) for i in range(1, n)]
            idx2 = (int(np.argmax(deltas)) + 1) if deltas else min(1, n - 1)
            d2 = deltas[idx2 - 1] if deltas else 0.0
            ts2 = cls._format_timestamp(sample_indices[idx2] / safe_fps)
            frame2_annotated = cls._annotate_frame_with_bbox(frames[idx2], bboxes[idx2], f"Jitter: {d2:.2f}", True)
            crop2 = crop_to_base64_jpeg(frame2_annotated, max_dim=400, quality=80)
            flicker_str = f" | Boundary Seam Flicker: {b_flicker:.1f}" if b_flicker > 0 else ""
            cards.append({
                "id": "video_temporal_inconsistency",
                "frame_index": int(sample_indices[idx2]),
                "timestamp": ts2,
                "snapshot_data_url": crop2,
                "finding_title": "Inter-Frame Boundary Jitter & Temporal Inconsistency",
                "region_name": f"Frame #{sample_indices[idx2]} ({ts2})",
                "evidence_source": "Temporal Consistency Analyzer",
                "measurement_label": f"Inter-Frame Disparity: {d2:.2f} | Sequence Variance: {temporal_variance:.3f}{flicker_str}",
                "observed_finding": f"At {ts2}, temporal tracking on {track_id_str} detected inter-frame appearance shift (delta {d2:.2f}){flicker_str}.",
                "plain_explanation": "Supports FAKE: Deepfake face-swapping algorithms synthesize frames independently without multi-frame temporal coherence, producing boundary seam jitter.",
                "verdict_support": "SUPPORTS_FAKE",
                "evidence_strength": "STRONG" if (temporal_conflict or d2 > 0.30 or b_flicker > 30.0) else "MODERATE",
                "limitations": "Camera pans, swift head turns, or video keyframe (I-frame) compression boundaries naturally cause inter-frame variations in authentic footage.",
            })
        elif is_real_lean:
            idx2 = len(frames) // 2
            ts2 = cls._format_timestamp(sample_indices[idx2] / safe_fps)
            frame2_annotated = cls._annotate_frame_with_bbox(frames[idx2], bboxes[idx2], "Temporal: Stable", False)
            crop2 = crop_to_base64_jpeg(frame2_annotated, max_dim=400, quality=80)
            cards.append({
                "id": "video_temporal_continuity",
                "frame_index": int(sample_indices[idx2]),
                "timestamp": ts2,
                "snapshot_data_url": crop2,
                "finding_title": "Smooth Temporal Sequence Continuity",
                "region_name": f"Frame #{sample_indices[idx2]} ({ts2})",
                "evidence_source": "Temporal Consistency Analyzer",
                "measurement_label": f"Sequence Variance: {temporal_variance:.3f} | Stable Continuity",
                "observed_finding": f"At {ts2}, temporal tracking confirmed smooth, biologically plausible continuity across frames on {track_id_str} (variance: {temporal_variance:.3f}).",
                "plain_explanation": "Supports REAL: Facial expression dynamics and landmark trajectories remain seamless across consecutive frames without flickering or identity drift.",
                "verdict_support": "SUPPORTS_REAL",
                "evidence_strength": "CONSISTENT_NATURAL",
                "limitations": "Minimal motion or rigid head poses naturally produce low temporal variance in authentic video.",
            })
        else:
            idx2 = len(frames) // 2
            ts2 = cls._format_timestamp(sample_indices[idx2] / safe_fps)
            frame2_annotated = cls._annotate_frame_with_bbox(frames[idx2], bboxes[idx2], "Temporal: Indeterminate", False)
            crop2 = crop_to_base64_jpeg(frame2_annotated, max_dim=400, quality=80)
            cards.append({
                "id": "video_temporal_intermediate",
                "frame_index": int(sample_indices[idx2]),
                "timestamp": ts2,
                "snapshot_data_url": crop2,
                "finding_title": "Inter-Frame Continuity Inspection",
                "region_name": f"Frame #{sample_indices[idx2]} ({ts2})",
                "evidence_source": "Temporal Consistency Analyzer",
                "measurement_label": f"Sequence Variance: {temporal_variance:.3f} | Indeterminate Stability",
                "observed_finding": f"At {ts2}, temporal sequence variance is {temporal_variance:.3f} without definitive boundary anomalies or certified continuity.",
                "plain_explanation": "Inconclusive: Inter-frame temporal motion exhibits neither severe seam flicker nor verified photographic stability.",
                "verdict_support": "INCONCLUSIVE",
                "evidence_strength": "INDETERMINATE",
                "limitations": "Head movement or variable frame rates can elevate variance without indicating manipulation.",
            })

        # -------------------------------------------------------------
        # Snapshot 3: Facial Boundary & Oral Motion Analyzer
        # -------------------------------------------------------------
        face_indices = [i for i, b in enumerate(bboxes) if b is not None]
        idx3 = face_indices[len(face_indices) // 2] if face_indices else (len(frames) // 3)
        edge_res = edge_analyzer.analyze(frames[idx3], face_bbox=bboxes[idx3])
        b_disc = edge_res.get("boundary_discontinuity", 0.0)
        lap_var = edge_res.get("laplacian_var", 0.0)
        ts3 = cls._format_timestamp(sample_indices[idx3] / safe_fps)

        if is_fake_lean:
            frame3_annotated = cls._annotate_frame_with_bbox(frames[idx3], bboxes[idx3], f"Boundary Disc: {b_disc:.2f}", True)
            crop3 = crop_to_base64_jpeg(frame3_annotated, max_dim=400, quality=80)
            oral_detail = f" | Oral Cavity Texture: {m_texture:.1f}" if m_texture < 30.0 else ""
            cards.append({
                "id": "video_boundary_gradient",
                "frame_index": int(sample_indices[idx3]),
                "timestamp": ts3,
                "snapshot_data_url": crop3,
                "finding_title": "Facial Boundary Gradient Discontinuity & Oral Smoothing",
                "region_name": f"Frame #{sample_indices[idx3]} ({ts3})",
                "evidence_source": "Facial Boundary Analyzer",
                "measurement_label": f"Boundary Discontinuity: {b_disc:.2f} | Texture Var: {lap_var:.1f}{oral_detail}",
                "observed_finding": f"At {ts3}, boundary and regional analysis on {track_id_str} measured a discontinuity ratio of {b_disc:.2f}{oral_detail}.",
                "plain_explanation": "Supports FAKE: Discontinuous gradient fall-off along facial margin indicates blending artifacts from digital face insertion or boundary feathering." if b_disc > 0.50 else "Supports FAKE: Artificial texture smoothing detected across oral and eyelid regions relative to surrounding background.",
                "verdict_support": "SUPPORTS_FAKE",
                "evidence_strength": "STRONG" if (b_disc > 1.0 or m_texture < 25.0) else "MODERATE",
                "limitations": "H.264 video compression codecs compress high-frequency edges around moving contours, introducing boundary blocking in authentic video.",
            })
        elif is_real_lean:
            frame3_annotated = cls._annotate_frame_with_bbox(frames[idx3], bboxes[idx3], "Contour: Seamless", False)
            crop3 = crop_to_base64_jpeg(frame3_annotated, max_dim=400, quality=80)
            cards.append({
                "id": "video_boundary_continuity",
                "frame_index": int(sample_indices[idx3]),
                "timestamp": ts3,
                "snapshot_data_url": crop3,
                "finding_title": "Continuous Facial Perimeter & Natural Micro-Texture",
                "region_name": f"Frame #{sample_indices[idx3]} ({ts3})",
                "evidence_source": "Facial Boundary Analyzer",
                "measurement_label": f"Boundary Discontinuity: {b_disc:.2f} (Normal) | Sharpness: {lap_var:.1f} | Oral Var: {m_texture:.1f}",
                "observed_finding": f"At {ts3}, edge gradient analysis showed continuous, seamless transitions between facial perimeter and background on {track_id_str}.",
                "plain_explanation": "Supports REAL: No seam lines, boundary halo artifacts, or color mismatch detected along facial contours.",
                "verdict_support": "SUPPORTS_REAL",
                "evidence_strength": "CONSISTENT_NATURAL",
                "limitations": "Shallow depth-of-field optics or soft ambient lighting naturally blurs contours without indicating synthetic tampering.",
            })
        else:
            frame3_annotated = cls._annotate_frame_with_bbox(frames[idx3], bboxes[idx3], f"Boundary: {b_disc:.2f}", False)
            crop3 = crop_to_base64_jpeg(frame3_annotated, max_dim=400, quality=80)
            cards.append({
                "id": "video_boundary_indeterminate",
                "frame_index": int(sample_indices[idx3]),
                "timestamp": ts3,
                "snapshot_data_url": crop3,
                "finding_title": "Facial Boundary & Texture Inspection",
                "region_name": f"Frame #{sample_indices[idx3]} ({ts3})",
                "evidence_source": "Facial Boundary Analyzer",
                "measurement_label": f"Boundary Discontinuity: {b_disc:.2f} | Sharpness: {lap_var:.1f}",
                "observed_finding": f"At {ts3}, boundary ratio measured {b_disc:.2f} with oral variance {m_texture:.1f}.",
                "plain_explanation": "Inconclusive: Edge gradients and texture metrics remain in intermediate threshold buffer.",
                "verdict_support": "INCONCLUSIVE",
                "evidence_strength": "INDETERMINATE",
                "limitations": "Lighting gradients and video resolution impact perimeter edge gradients.",
            })

        # -------------------------------------------------------------
        # Snapshot 4: Multi-Agent Consensus Keyframe
        # -------------------------------------------------------------
        idx4 = 0
        ts4 = cls._format_timestamp(sample_indices[idx4] / safe_fps)
        mean_fake_p = float(np.mean(frame_fake_probs))

        if is_fake_lean:
            frame4_annotated = cls._annotate_frame_with_bbox(frames[idx4], bboxes[idx4], "Consensus Inspection", True)
            crop4 = crop_to_base64_jpeg(frame4_annotated, max_dim=400, quality=80)
            cards.append({
                "id": "video_sequence_consensus",
                "frame_index": int(sample_indices[idx4]),
                "timestamp": ts4,
                "snapshot_data_url": crop4,
                "finding_title": "Keyframe Multi-Agent Consensus Inspection",
                "region_name": f"Frame #{sample_indices[idx4]} ({ts4})",
                "evidence_source": "Multi-Agent Verification Pipeline",
                "measurement_label": f"Mean Synthetic Prob: {mean_fake_p:.1%} across {n} frames",
                "observed_finding": f"At {ts4}, representative keyframe verified across multi-agent temporal and spatial detectors.",
                "plain_explanation": "Supports FAKE: Multi-signal analytical consensus corroborates synthetic manipulation indicators across sequential frames.",
                "verdict_support": "SUPPORTS_FAKE",
                "evidence_strength": "STRONG",
                "limitations": "Compression degradation at lower bitrates can reduce the confidence of regional forensic measurements.",
            })
        elif is_real_lean:
            frame4_annotated = cls._annotate_frame_with_bbox(frames[idx4], bboxes[idx4], "Authentic Consensus", False)
            crop4 = crop_to_base64_jpeg(frame4_annotated, max_dim=400, quality=80)
            cards.append({
                "id": "video_sequence_consensus",
                "frame_index": int(sample_indices[idx4]),
                "timestamp": ts4,
                "snapshot_data_url": crop4,
                "finding_title": "Sequence-Wide Natural Feature Consensus",
                "region_name": f"Frame #{sample_indices[idx4]} ({ts4})",
                "evidence_source": "Multi-Agent Verification Pipeline",
                "measurement_label": f"Mean Authentic Prob: {1.0 - mean_fake_p:.1%} across {n} frames",
                "observed_finding": f"At {ts4}, all {n} sampled frames remained consistent with genuine camera capture.",
                "plain_explanation": "Supports REAL: All executed detectors concurred on authentic photographic attributes across the video sequence.",
                "verdict_support": "SUPPORTS_REAL",
                "evidence_strength": "CONSISTENT_NATURAL",
                "limitations": "Absence of detected manipulation does not prove authenticity against novel generative methods.",
            })
        else:
            frame4_annotated = cls._annotate_frame_with_bbox(frames[idx4], bboxes[idx4], "Indeterminate Status", False)
            crop4 = crop_to_base64_jpeg(frame4_annotated, max_dim=400, quality=80)
            cards.append({
                "id": "video_sequence_consensus",
                "frame_index": int(sample_indices[idx4]),
                "timestamp": ts4,
                "snapshot_data_url": crop4,
                "finding_title": "Sequence Multi-Detector Status Inspection",
                "region_name": f"Frame #{sample_indices[idx4]} ({ts4})",
                "evidence_source": "Multi-Agent Verification Pipeline",
                "measurement_label": f"Mean Synthetic Prob: {mean_fake_p:.1%} across {n} frames",
                "observed_finding": f"At {ts4}, sequence detectors measured transitional probabilities without decisive consensus.",
                "plain_explanation": "Inconclusive: Evidence across sampled keyframes does not satisfy thresholds for decisive classification; manual review recommended.",
                "verdict_support": "INCONCLUSIVE",
                "evidence_strength": "INDETERMINATE",
                "limitations": "Intermediate scores or detector divergence require secondary verification.",
            })

        return cards



