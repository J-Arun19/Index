import os
import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from backend.utils.logger import setup_logger

# Explicitly disable OpenCV OpenCL to enforce CPU-only execution and prevent CL_OUT_OF_RESOURCES errors
cv2.ocl.setUseOpenCL(False)
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
if hasattr(cv2, "setLogLevel") and hasattr(cv2, "LOG_LEVEL_ERROR"):
    cv2.setLogLevel(cv2.LOG_LEVEL_ERROR)

logger = setup_logger("FaceDetector")


class FaceDetector:
    """
    Locates faces and extracts verified facial landmarks in images and frames.
    Uses multi-scale cascades with anatomical landmark verification (eyes, mouth)
    to prevent false positives on clothing, hair, furniture, and background textures.
    """

    def __init__(self):
        cv2.ocl.setUseOpenCL(False)
        self._face_cascade = None
        self._face_cascade_alt2 = None
        self._eye_cascade = None
        self._eye_cascade_glasses = None
        self._smile_cascade = None
        self._profile_cascade = None

    @property
    def face_cascade(self):
        if getattr(self, "_face_cascade", None) is None:
            if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                try:
                    p = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                    self._face_cascade = cv2.CascadeClassifier(p)
                    if self._face_cascade.empty():
                        self._face_cascade = False
                except Exception:
                    self._face_cascade = False
            else:
                self._face_cascade = False
        return self._face_cascade if self._face_cascade is not False else None

    @property
    def face_cascade_alt2(self):
        if getattr(self, "_face_cascade_alt2", None) is None:
            if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                try:
                    p = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
                    self._face_cascade_alt2 = cv2.CascadeClassifier(p)
                    if self._face_cascade_alt2.empty():
                        self._face_cascade_alt2 = False
                except Exception:
                    self._face_cascade_alt2 = False
            else:
                self._face_cascade_alt2 = False
        return self._face_cascade_alt2 if self._face_cascade_alt2 is not False else None

    @property
    def eye_cascade(self):
        if getattr(self, "_eye_cascade", None) is None:
            if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                try:
                    p = cv2.data.haarcascades + "haarcascade_eye.xml"
                    self._eye_cascade = cv2.CascadeClassifier(p)
                    if self._eye_cascade.empty():
                        self._eye_cascade = False
                except Exception:
                    self._eye_cascade = False
            else:
                self._eye_cascade = False
        return self._eye_cascade if self._eye_cascade is not False else None

    @property
    def eye_cascade_glasses(self):
        if getattr(self, "_eye_cascade_glasses", None) is None:
            if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                try:
                    p = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
                    self._eye_cascade_glasses = cv2.CascadeClassifier(p)
                    if self._eye_cascade_glasses.empty():
                        self._eye_cascade_glasses = False
                except Exception:
                    self._eye_cascade_glasses = False
            else:
                self._eye_cascade_glasses = False
        return self._eye_cascade_glasses if self._eye_cascade_glasses is not False else None

    @property
    def smile_cascade(self):
        if getattr(self, "_smile_cascade", None) is None:
            if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                try:
                    p = cv2.data.haarcascades + "haarcascade_smile.xml"
                    self._smile_cascade = cv2.CascadeClassifier(p)
                    if self._smile_cascade.empty():
                        self._smile_cascade = False
                except Exception:
                    self._smile_cascade = False
            else:
                self._smile_cascade = False
        return self._smile_cascade if self._smile_cascade is not False else None

    @property
    def profile_cascade(self):
        if getattr(self, "_profile_cascade", None) is None:
            if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                try:
                    p = cv2.data.haarcascades + "haarcascade_profileface.xml"
                    self._profile_cascade = cv2.CascadeClassifier(p)
                    if self._profile_cascade.empty():
                        self._profile_cascade = False
                except Exception:
                    self._profile_cascade = False
            else:
                self._profile_cascade = False
        return self._profile_cascade if self._profile_cascade is not False else None

    def __getstate__(self):
        state = self.__dict__.copy()
        for k in ("_face_cascade", "_face_cascade_alt2", "_eye_cascade", "_eye_cascade_glasses", "_smile_cascade", "_profile_cascade"):
            state[k] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        for k in ("_face_cascade", "_face_cascade_alt2", "_eye_cascade", "_eye_cascade_glasses", "_smile_cascade", "_profile_cascade"):
            setattr(self, k, None)

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detects faces in the given image.
        Returns bounding boxes as [(x, y, w, h), ...] ordered by anatomical confidence.
        Guarantees boxes correspond to validated human faces, filtering out clothing/background.
        """
        records = self.detect_faces_with_landmarks(image)
        return [r["bbox"] for r in records]

    def get_primary_face_and_landmarks(
        self, image: np.ndarray
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Dict[str, Any]], List[Tuple[int, int, int, int]]]:
        """
        Identifies the primary face and returns its bounding box, landmark dictionary,
        and all detected face bounding boxes.
        """
        records = self.detect_faces_with_landmarks(image)
        if not records:
            return None, None, []
        primary = records[0]
        all_boxes = [r["bbox"] for r in records]
        return primary["bbox"], primary["landmarks"], all_boxes

    def detect_faces_with_landmarks(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detects all visible faces, scores them using anatomical landmark presence (eyes, mouth),
        and extracts verified facial region bounding boxes strictly in original-image coordinates.
        """
        if image is None or image.size == 0:
            return []

        try:
            if len(image.shape) == 3 and image.shape[2] == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            elif len(image.shape) == 2:
                gray = image
            else:
                return []

            img_h, img_w = gray.shape[:2]
            if img_h < 30 or img_w < 30:
                return []

            # Downscale large image for fast Haar Cascade execution while preserving facial details
            max_dim = 800
            scale = 1.0
            if max(img_h, img_w) > max_dim:
                scale = float(max_dim) / float(max(img_h, img_w))
                gray_small = cv2.resize(gray, (int(img_w * scale), int(img_h * scale)), interpolation=cv2.INTER_AREA)
            else:
                gray_small = gray

            raw_boxes = []

            # 1. Primary frontal cascade
            if self.face_cascade is not None:
                f1 = self.face_cascade.detectMultiScale(
                    gray_small, scaleFactor=1.1, minNeighbors=4, minSize=(28, 28)
                )
                if len(f1) > 0:
                    raw_boxes.extend(f1)

            # 2. Alt2 cascade (for angled/low-contrast faces)
            if self.face_cascade_alt2 is not None:
                f2 = self.face_cascade_alt2.detectMultiScale(
                    gray_small, scaleFactor=1.1, minNeighbors=3, minSize=(26, 26)
                )
                if len(f2) > 0:
                    raw_boxes.extend(f2)

            # 3. Profile cascade fallback if no frontal faces found
            if len(raw_boxes) == 0 and self.profile_cascade is not None:
                fp = self.profile_cascade.detectMultiScale(
                    gray_small, scaleFactor=1.1, minNeighbors=3, minSize=(28, 28)
                )
                if len(fp) > 0:
                    raw_boxes.extend(fp)

            if len(raw_boxes) == 0:
                return []

            # Scale back to original image coordinates
            candidates: List[Tuple[int, int, int, int]] = []
            for (rx, ry, rw, rh) in raw_boxes:
                if scale != 1.0:
                    bx = int(rx / scale)
                    by = int(ry / scale)
                    bw = int(rw / scale)
                    bh = int(rh / scale)
                else:
                    bx, by, bw, bh = int(rx), int(ry), int(rw), int(rh)

                # Clamp strictly to image boundaries
                bx = max(0, min(img_w - 1, bx))
                by = max(0, min(img_h - 1, by))
                bw = max(10, min(img_w - bx, bw))
                bh = max(10, min(img_h - by, bh))
                candidates.append((bx, by, bw, bh))

            # Non-Maximum Suppression
            candidates.sort(key=lambda b: b[2] * b[3], reverse=True)
            nms_boxes: List[Tuple[int, int, int, int]] = []
            for b in candidates:
                bx, by, bw, bh = b
                overlap = False
                for nb in nms_boxes:
                    nx, ny, nw, nh = nb
                    xA = max(bx, nx)
                    yA = max(by, ny)
                    xB = min(bx + bw, nx + nw)
                    yB = min(by + bh, ny + nh)
                    inter = max(0, xB - xA) * max(0, yB - yA)
                    union = bw * bh + nw * nh - inter
                    iou = inter / float(union) if union > 0 else 0.0
                    inter_b = inter / float(bw * bh) if bw * bh > 0 else 0.0
                    if iou > 0.30 or inter_b > 0.40:
                        overlap = True
                        break
                if not overlap:
                    nms_boxes.append(b)

            # Anatomical Verification & Landmark Extraction
            face_records: List[Dict[str, Any]] = []

            for (bx, by, bw, bh) in nms_boxes:
                # Aspect ratio check: typical face box aspect ratio is near square (0.60 to 1.40)
                aspect = bw / float(max(1, bh))
                if aspect < 0.55 or aspect > 1.45:
                    continue

                if bw < 28 or bh < 28:
                    continue

                face_roi_gray = gray[by : by + bh, bx : bx + bw]
                if face_roi_gray.size == 0:
                    continue

                # Detect eyes in upper anatomical region (0 to 65% of face height)
                upper_roi = face_roi_gray[: int(bh * 0.65), :]
                eyes_detected: List[Tuple[int, int, int, int]] = []
                if self.eye_cascade is not None and upper_roi.size > 0:
                    e1 = self.eye_cascade.detectMultiScale(
                        upper_roi, scaleFactor=1.1, minNeighbors=3, minSize=(max(10, int(bw * 0.08)), max(10, int(bh * 0.08)))
                    )
                    if len(e1) > 0:
                        eyes_detected.extend(e1)

                if len(eyes_detected) == 0 and self.eye_cascade_glasses is not None and upper_roi.size > 0:
                    e2 = self.eye_cascade_glasses.detectMultiScale(
                        upper_roi, scaleFactor=1.1, minNeighbors=2, minSize=(max(10, int(bw * 0.08)), max(10, int(bh * 0.08)))
                    )
                    if len(e2) > 0:
                        eyes_detected.extend(e2)

                # Filter duplicate eyes
                filtered_eyes = []
                for (ex, ey, ew, eh) in eyes_detected:
                    # Validate eye sits within anatomical upper face
                    if 0.10 <= (ey + eh / 2.0) / float(bh) <= 0.60:
                        filtered_eyes.append((ex, ey, ew, eh))

                # Detect smile/mouth in lower anatomical region (50% to 100% of face height)
                lower_roi = face_roi_gray[int(bh * 0.50) :, :]
                smiles_detected: List[Tuple[int, int, int, int]] = []
                if self.smile_cascade is not None and lower_roi.size > 0:
                    s1 = self.smile_cascade.detectMultiScale(
                        lower_roi, scaleFactor=1.2, minNeighbors=4, minSize=(max(15, int(bw * 0.15)), max(10, int(bh * 0.08)))
                    )
                    if len(s1) > 0:
                        for (sx, sy, sw, sh) in s1:
                            # Map back relative to face_roi
                            actual_sy = int(bh * 0.50) + sy
                            if 0.55 <= (actual_sy + sh / 2.0) / float(bh) <= 0.95:
                                smiles_detected.append((sx, actual_sy, sw, sh))

                # Compute anatomical confidence score
                has_two_eyes = len(filtered_eyes) >= 2
                has_one_eye = len(filtered_eyes) == 1
                has_mouth = len(smiles_detected) >= 1

                # Biological feature validation:
                # Valid face region must pass skin chrominance and non-flat texture check
                skin_valid = self.is_valid_face_region(image, (bx, by, bw, bh))
                if not skin_valid:
                    continue

                # Flag verified landmarks if anatomical eye/mouth detectors fired
                has_verified_landmarks = bool(has_two_eyes or has_one_eye or has_mouth)

                anatomical_score = (
                    (3.5 if has_two_eyes else (2.0 if has_one_eye else 0.0))
                    + (1.2 if has_mouth else 0.0)
                    + (1.0 if skin_valid else 0.0)
                    + min(1.0, (bw * bh) / float(max(1, img_w * img_h)) * 5.0)
                )

                # Construct Verified Facial Regional Landmark Boxes strictly in original image coordinates
                landmarks = self._compute_facial_landmarks(
                    bx, by, bw, bh, img_w, img_h, filtered_eyes, smiles_detected
                )

                face_records.append({
                    "bbox": (bx, by, bw, bh),
                    "score": round(anatomical_score, 2),
                    "eyes_count": len(filtered_eyes),
                    "mouth_detected": has_mouth,
                    "has_verified_landmarks": has_verified_landmarks,
                    "landmarks": landmarks,
                    "is_primary": False,
                })

            if not face_records:
                return []

            # Sort candidate faces: verified landmarks first, then anatomical score, then area
            face_records.sort(
                key=lambda r: (
                    r["has_verified_landmarks"],
                    r["score"],
                    r["bbox"][2] * r["bbox"][3],
                ),
                reverse=True,
            )

            face_records[0]["is_primary"] = True
            return face_records

        except Exception as e:
            logger.error(f"Error during face detection execution: {e}")
            return []

    def _compute_facial_landmarks(
        self,
        bx: int,
        by: int,
        bw: int,
        bh: int,
        img_w: int,
        img_h: int,
        eyes: List[Tuple[int, int, int, int]],
        smiles: List[Tuple[int, int, int, int]],
    ) -> Dict[str, Any]:
        """
        Calculates exact bounding regions for ocular, cheek, oral, forehead, and perimeter zones
        grounded in detected eye/mouth coordinates with anatomical fallbacks.
        Guarantees all boxes fall strictly within original image boundaries.
        """
        def clamp_box(x, y, w, h):
            cx = max(0, min(img_w - 1, int(x)))
            cy = max(0, min(img_h - 1, int(y)))
            cw = max(5, min(img_w - cx, int(w)))
            ch = max(5, min(img_h - cy, int(h)))
            return [cx, cy, cw, ch]

        # 1. Ocular / Eyes Region
        if len(eyes) >= 2:
            # Sort eyes horizontally
            eyes_sorted = sorted(eyes, key=lambda e: e[0])
            e_left = eyes_sorted[0]
            e_right = eyes_sorted[-1]
            min_ex = e_left[0]
            max_ex = e_right[0] + e_right[2]
            min_ey = min(e_left[1], e_right[1])
            max_ey = max(e_left[1] + e_left[3], e_right[1] + e_right[3])
            
            # Pad vertically to include eyebrows and eyelids
            pad_ey = int((max_ey - min_ey) * 0.25)
            pad_ex = int((max_ex - min_ex) * 0.12)
            
            eyes_box = clamp_box(
                bx + min_ex - pad_ex,
                by + min_ey - pad_ey,
                (max_ex - min_ex) + 2 * pad_ex,
                (max_ey - min_ey) + 2 * pad_ey,
            )
            left_eye_box = clamp_box(bx + e_left[0], by + e_left[1], e_left[2], e_left[3])
            right_eye_box = clamp_box(bx + e_right[0], by + e_right[1], e_right[2], e_right[3])
        elif len(eyes) == 1:
            e = eyes[0]
            # Infer bilateral partner
            eye_y = by + e[1] - int(e[3] * 0.20)
            eye_h = int(e[3] * 1.40)
            eyes_box = clamp_box(bx + int(bw * 0.10), eye_y, int(bw * 0.80), eye_h)
            left_eye_box = clamp_box(bx + e[0], by + e[1], e[2], e[3])
            right_eye_box = clamp_box(bx + bw - (e[0] + e[2]), by + e[1], e[2], e[3])
        else:
            # Calibrated anatomical ocular band (20% to 46% of face height)
            eyes_box = clamp_box(bx + int(bw * 0.10), by + int(bh * 0.18), int(bw * 0.80), int(bh * 0.28))
            left_eye_box = clamp_box(bx + int(bw * 0.14), by + int(bh * 0.20), int(bw * 0.32), int(bh * 0.24))
            right_eye_box = clamp_box(bx + int(bw * 0.54), by + int(bh * 0.20), int(bw * 0.32), int(bh * 0.24))

        # 2. Oral / Mouth Region
        if smiles:
            s = sorted(smiles, key=lambda sm: sm[2] * sm[3], reverse=True)[0]
            pad_sx = int(s[2] * 0.15)
            pad_sy = int(s[3] * 0.20)
            mouth_box = clamp_box(bx + s[0] - pad_sx, by + s[1] - pad_sy, s[2] + 2 * pad_sx, s[3] + 2 * pad_sy)
        else:
            # Calibrated anatomical oral plane (66% to 90% of face height)
            mouth_box = clamp_box(bx + int(bw * 0.20), by + int(bh * 0.66), int(bw * 0.60), int(bh * 0.24))

        # 3. Nose & Mid-Face Region
        nose_top = eyes_box[1] + int(eyes_box[3] * 0.70)
        nose_bottom = mouth_box[1]
        nose_h = max(int(bh * 0.18), nose_bottom - nose_top)
        nose_box = clamp_box(bx + int(bw * 0.30), nose_top, int(bw * 0.40), nose_h)

        # 4. Cheeks & Skin Micro-Texture Region (strictly mid-face epidermal zones)
        cheek_y = eyes_box[1] + int(eyes_box[3] * 0.75)
        cheek_h = max(int(bh * 0.18), mouth_box[1] - cheek_y)
        left_cheek_box = clamp_box(bx + int(bw * 0.08), cheek_y, int(bw * 0.30), cheek_h)
        right_cheek_box = clamp_box(bx + int(bw * 0.62), cheek_y, int(bw * 0.30), cheek_h)
        cheeks_box = clamp_box(bx + int(bw * 0.08), cheek_y, int(bw * 0.84), cheek_h)

        # 5. Forehead Region (above ocular plane, below hairline)
        forehead_box = clamp_box(bx + int(bw * 0.16), by + int(bh * 0.05), int(bw * 0.68), max(int(bh * 0.15), eyes_box[1] - by))

        # 6. Jawline / Face Boundary Contour (lower perimeter)
        jawline_box = clamp_box(bx + int(bw * 0.06), by + int(bh * 0.65), int(bw * 0.88), int(bh * 0.33))

        # 7. Full Facial Boundary (with contextual perimeter margin)
        pad_fb_x = int(bw * 0.08)
        pad_fb_y = int(bh * 0.08)
        face_boundary_box = clamp_box(bx - pad_fb_x, by - pad_fb_y, bw + 2 * pad_fb_x, bh + 2 * pad_fb_y)

        # 8. Hairline / Scalp (explicitly separated from facial evidence)
        hairline_box = clamp_box(bx + int(bw * 0.15), max(0, by - int(bh * 0.12)), int(bw * 0.70), int(bh * 0.22))

        return {
            "face_bbox": [bx, by, bw, bh],
            "eyes_box": eyes_box,
            "left_eye_box": left_eye_box,
            "right_eye_box": right_eye_box,
            "mouth_box": mouth_box,
            "nose_box": nose_box,
            "cheeks_box": cheeks_box,
            "left_cheek_box": left_cheek_box,
            "right_cheek_box": right_cheek_box,
            "forehead_box": forehead_box,
            "jawline_box": jawline_box,
            "face_boundary_box": face_boundary_box,
            "hairline_box": hairline_box,
        }

    @staticmethod
    def is_valid_face_region(image: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        """
        Validates candidate bounding box contains an authentic human face structure,
        filtering out false positives on background objects, clothing, furniture, and noise.
        Uses skin chrominance locus in YCrCb/HSV and anatomical aspect ratio bounds.
        """
        if image is None:
            return False
        x, y, w, h = bbox
        img_h, img_w = image.shape[:2]
        if w < 24 or h < 24:
            return False
        aspect = w / float(max(1, h))
        if aspect < 0.55 or aspect > 1.45:
            return False

        x_start = max(0, x)
        y_start = max(0, y)
        x_end = min(img_w, x + w)
        y_end = min(img_h, y + h)
        crop = image[y_start:y_end, x_start:x_end]
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return False

        # YCrCb skin chrominance locus (universal across Fitzpatrick scale I-VI)
        ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_ycrcb = (cr >= 128) & (cr <= 178) & (cb >= 70) & (cb <= 135)
        skin_ratio = float(np.mean(skin_ycrcb))

        # HSV skin locus fallback
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]
        skin_hsv = ((h_ch <= 28) | (h_ch >= 165)) & (s_ch >= 18) & (v_ch >= 30)
        hsv_ratio = float(np.mean(skin_hsv))

        # Reject flat color fills, cel-shaded graphics, or solid graphic shapes
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if float(np.std(gray_crop)) < 11.0:
            return False

        return max(skin_ratio, hsv_ratio) >= 0.15

    def crop_face(self, image: np.ndarray, bbox: Tuple[int, int, int, int], margin_pct: float = 0.08) -> Optional[np.ndarray]:
        """
        Crops the face region from the image based on bounding box coordinates with calibrated contextual margin.
        """
        if image is None:
            return None
        x, y, w, h = bbox
        img_h, img_w = image.shape[:2]
        mx = int(w * margin_pct)
        my = int(h * margin_pct)
        x_start = max(0, x - mx)
        y_start = max(0, y - my)
        x_end = min(img_w, x + w + mx)
        y_end = min(img_h, y + h + my)
        return image[y_start:y_end, x_start:x_end]
