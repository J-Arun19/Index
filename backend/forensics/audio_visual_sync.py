import os
import shutil
import subprocess
import tempfile
import numpy as np
import scipy.io.wavfile
import scipy.signal
import cv2
from typing import Dict, Any, List, Optional, Tuple
from backend.utils.logger import setup_logger

logger = setup_logger("AudioVisualSync")


class AudioVisualSyncAnalyzer:
    """
    Forensic Audio-Visual Temporal Synchronization & Lip-Sync Analyzer.
    
    Extracts audio from video containers via FFmpeg, evaluates speech presence
    using spectral voice-activity detection (VAD), tracks visual mouth aperture
    dynamics across video frames, and computes cross-modal acoustic-visual
    correlation and temporal offset.
    
    Transparently reports standard forensic statuses:
    - ANALYZED: Successful empirical acoustic-aperture alignment analysis
    - NOT AVAILABLE — NO AUDIO TRACK: Video has no audio stream
    - NOT APPLICABLE — NO SPEECH DETECTED: Audio track contains no vocal speech patterns
    - UNAVAILABLE — MODEL NOT CONFIGURED: Deep phoneme-viseme model weights missing
    """

    KNOWN_FFMPEG_PATHS = [
        r"C:\Program Files\KMPlayer 64X\LAVFilters64\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ]

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.ffmpeg_path = self._locate_ffmpeg()
        self.ffprobe_path = self._locate_ffprobe()

    def _locate_ffmpeg(self) -> Optional[str]:
        """Locates a functional ffmpeg binary on the system."""
        # 1. Check PATH
        from_path = shutil.which("ffmpeg")
        if from_path and os.path.isfile(from_path):
            return from_path
        
        # 2. Check environment variable
        env_path = os.environ.get("FFMPEG_PATH")
        if env_path and os.path.isfile(env_path):
            return env_path

        # 3. Check known common paths
        for p in self.KNOWN_FFMPEG_PATHS:
            if os.path.isfile(p):
                return p

        # 4. Check bundled imageio_ffmpeg
        try:
            import imageio_ffmpeg
            img_ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            if img_ffmpeg and os.path.isfile(img_ffmpeg):
                return img_ffmpeg
        except Exception as e:
            logger.debug(f"imageio_ffmpeg discovery failed: {e}")

        return None

    def _locate_ffprobe(self) -> Optional[str]:
        """Locates a functional ffprobe binary if available."""
        from_path = shutil.which("ffprobe")
        if from_path and os.path.isfile(from_path):
            return from_path
        env_path = os.environ.get("FFPROBE_PATH")
        if env_path and os.path.isfile(env_path):
            return env_path
        if self.ffmpeg_path:
            dir_name = os.path.dirname(self.ffmpeg_path)
            candidate = os.path.join(dir_name, "ffprobe.exe" if os.name == "nt" else "ffprobe")
            if os.path.isfile(candidate):
                return candidate
        return None

    def probe_streams(self, video_path: str) -> Dict[str, Any]:
        """
        Performs structured stream probing using ffprobe (if present) or ffmpeg banner output.
        Returns a dictionary with stream counts, types, codecs, and error details.
        """
        if not self.ffmpeg_path:
            return {
                "success": False,
                "error": "FFmpeg binary not found on host system.",
                "has_audio": False,
                "audio_streams": 0,
                "video_streams": 0,
                "streams": [],
            }

        if not os.path.isfile(video_path):
            return {
                "success": False,
                "error": f"Video file not found: {video_path}",
                "has_audio": False,
                "audio_streams": 0,
                "video_streams": 0,
                "streams": [],
            }

        # 1. Try structured ffprobe JSON if available
        if self.ffprobe_path:
            try:
                cmd_ffprobe = [
                    self.ffprobe_path,
                    "-v", "error",
                    "-show_streams",
                    "-of", "json",
                    video_path,
                ]
                proc = subprocess.run(
                    cmd_ffprobe,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=15,
                )
                if proc.returncode == 0 and proc.stdout:
                    import json
                    probe_data = json.loads(proc.stdout)
                    raw_streams = probe_data.get("streams", [])
                    audio_count = sum(1 for s in raw_streams if s.get("codec_type") == "audio")
                    video_count = sum(1 for s in raw_streams if s.get("codec_type") == "video")
                    return {
                        "success": True,
                        "error": None,
                        "has_audio": (audio_count > 0),
                        "audio_streams": audio_count,
                        "video_streams": video_count,
                        "streams": raw_streams,
                    }
            except Exception as e:
                logger.debug(f"ffprobe invocation failed, falling back to ffmpeg probe: {e}")

        # 2. Structured ffmpeg stream inspection
        try:
            cmd_probe = [
                self.ffmpeg_path,
                "-hide_banner",
                "-i", video_path,
            ]
            probe_proc = subprocess.run(
                cmd_probe,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            stderr_out = probe_proc.stderr or ""
            
            # Match standard FFmpeg stream declarations:
            # Stream #0:0[0x1](und): Video: h264 ...
            # Stream #0:1[0x2](und): Audio: aac ...
            import re
            pattern = re.compile(
                r"Stream #(\d+:\d+)(?:\[.*?\])?(?:\(.*?\))?:\s*([A-Za-z]+):\s*([^,\r\n]+)",
                re.IGNORECASE,
            )
            parsed_streams = []
            audio_count = 0
            video_count = 0
            for m in pattern.finditer(stderr_out):
                st_idx = m.group(1)
                st_type = m.group(2).lower()
                st_codec = m.group(3).strip()
                parsed_streams.append({
                    "index": st_idx,
                    "codec_type": st_type,
                    "codec_name": st_codec,
                })
                if st_type == "audio":
                    audio_count += 1
                elif st_type == "video":
                    video_count += 1

            # Fallback check if regex missed an unusual stream syntax but "Audio:" is clearly in stderr
            if audio_count == 0 and "audio:" in stderr_out.lower():
                audio_count = 1

            return {
                "success": True,
                "error": None,
                "has_audio": (audio_count > 0),
                "audio_streams": audio_count,
                "video_streams": video_count,
                "streams": parsed_streams,
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": "FFmpeg stream probe timed out.",
                "has_audio": False,
                "audio_streams": 0,
                "video_streams": 0,
                "streams": [],
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"FFmpeg stream probe failed: {e}",
                "has_audio": False,
                "audio_streams": 0,
                "video_streams": 0,
                "streams": [],
            }

    def extract_audio(
        self, video_path: str
    ) -> Tuple[bool, Optional[np.ndarray], str, str]:
        """
        Extracts 16kHz mono 16-bit PCM WAV audio from the video file.
        Returns: (has_audio_stream, audio_samples_float32, message, status_code)
        status_code is one of:
        - "SUCCESS": Audio successfully extracted
        - "NO_AUDIO_STREAM": Container confirmed to have no audio stream
        - "EXTRACTION_ERROR": Engine failure, binary missing, decode error, or corrupted stream
        """
        if not self.ffmpeg_path:
            return False, None, "FFmpeg binary not found on host system.", "EXTRACTION_ERROR"

        if not os.path.isfile(video_path):
            return False, None, f"Video file not found: {video_path}", "EXTRACTION_ERROR"

        # Structured stream probing
        probe = self.probe_streams(video_path)
        if not probe["success"]:
            return False, None, probe["error"] or "Stream probe failed.", "EXTRACTION_ERROR"

        if not probe["has_audio"]:
            return False, None, "Container has no audio stream.", "NO_AUDIO_STREAM"

        # Temporary WAV file
        temp_wav = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                temp_wav = f.name

            # Extract 16kHz mono PCM
            cmd_extract = [
                self.ffmpeg_path,
                "-y",
                "-i", video_path,
                "-vn",
                "-acodec", "pcm_s16le",
                "-ar", str(self.sample_rate),
                "-ac", "1",
                temp_wav,
            ]
            proc = subprocess.run(
                cmd_extract,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
            )

            if proc.returncode != 0:
                err_text = proc.stderr.decode("utf-8", errors="replace") if proc.stderr else "Unknown error"
                first_err = err_text.strip().splitlines()[-1] if err_text.strip() else "Process exited with error"
                return False, None, f"FFmpeg decoding failed: {first_err}", "EXTRACTION_ERROR"

            if not os.path.isfile(temp_wav) or os.path.getsize(temp_wav) < 44:
                return False, None, "No audio data decoded from container audio stream.", "EXTRACTION_ERROR"

            # Read WAV
            sr, data = scipy.io.wavfile.read(temp_wav)
            if data is None or len(data) == 0:
                return False, None, "Extracted audio stream is empty.", "EXTRACTION_ERROR"

            # Normalize to [-1.0, 1.0] float32
            if data.dtype == np.int16:
                samples = data.astype(np.float32) / 32768.0
            elif data.dtype == np.int32:
                samples = data.astype(np.float32) / 2147483648.0
            elif data.dtype == np.uint8:
                samples = (data.astype(np.float32) - 128.0) / 128.0
            else:
                samples = data.astype(np.float32)

            # Resample if sample rate differs
            if sr != self.sample_rate and sr > 0:
                num_target_samples = int(len(samples) * self.sample_rate / sr)
                samples = scipy.signal.resample(samples, num_target_samples)

            return True, samples, "Audio successfully extracted.", "SUCCESS"

        except subprocess.TimeoutExpired:
            return False, None, "FFmpeg audio extraction timed out.", "EXTRACTION_ERROR"
        except Exception as e:
            logger.warning(f"Audio extraction failed for {video_path}: {e}")
            return False, None, f"Audio extraction error: {e}", "EXTRACTION_ERROR"
        finally:
            if temp_wav and os.path.isfile(temp_wav):
                try:
                    os.remove(temp_wav)
                except Exception:
                    pass

    def detect_speech_activity(
        self,
        audio_samples: np.ndarray,
        frame_len_ms: float = 25.0,
        hop_len_ms: float = 10.0,
    ) -> Tuple[bool, float, np.ndarray, np.ndarray]:
        """
        Voice Activity Detection (VAD) via short-term energy and spectral centroid.
        Returns: (has_speech, speech_ratio, time_grid, speech_envelope)
        """
        if audio_samples is None or len(audio_samples) < int(self.sample_rate * 0.2):
            return False, 0.0, np.array([]), np.array([])

        frame_len = int(self.sample_rate * (frame_len_ms / 1000.0))
        hop_len = int(self.sample_rate * (hop_len_ms / 1000.0))
        num_frames = max(1, (len(audio_samples) - frame_len) // hop_len)

        energies = []
        speech_band_energies = []
        time_grid = []

        # Bandpass filter for vocal frequency band (300 Hz - 3400 Hz)
        try:
            sos = scipy.signal.butter(4, [300.0, 3400.0], btype="bandpass", fs=self.sample_rate, output="sos")
            vocal_audio = scipy.signal.sosfilt(sos, audio_samples)
        except Exception:
            vocal_audio = audio_samples

        for i in range(num_frames):
            start = i * hop_len
            end = start + frame_len
            chunk = audio_samples[start:end]
            vocal_chunk = vocal_audio[start:end]

            rms = float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) > 0 else 0.0
            vocal_rms = float(np.sqrt(np.mean(vocal_chunk ** 2))) if len(vocal_chunk) > 0 else 0.0

            energies.append(rms)
            speech_band_energies.append(vocal_rms)
            time_grid.append((start + frame_len / 2.0) / self.sample_rate)

        energies_arr = np.array(energies, dtype=np.float32)
        vocal_arr = np.array(speech_band_energies, dtype=np.float32)
        time_arr = np.array(time_grid, dtype=np.float32)

        if len(energies_arr) == 0:
            return False, 0.0, time_arr, energies_arr

        # Speech threshold: Vocal energy above background noise floor
        mean_vocal = float(np.mean(vocal_arr)) if len(vocal_arr) > 0 else 0.0
        p10 = float(np.percentile(vocal_arr, 10)) if len(vocal_arr) > 0 else 0.001
        p90 = float(np.percentile(vocal_arr, 90)) if len(vocal_arr) > 0 else 0.001

        if p90 > p10 * 1.5:
            threshold = p10 + 0.25 * (p90 - p10)
        else:
            threshold = min(0.02, max(0.005, p10 * 0.8))

        speech_mask = (vocal_arr >= threshold) & (energies_arr >= 0.005)
        speech_ratio = float(np.mean(speech_mask))

        has_speech = bool((speech_ratio >= 0.10 and mean_vocal >= 0.008) or (mean_vocal >= 0.02))
        return has_speech, round(speech_ratio, 3), time_arr, vocal_arr

    def track_mouth_aperture(
        self,
        frames: List[np.ndarray],
        timestamps: List[float],
        face_boxes: List[Optional[Tuple[int, int, int, int]]],
    ) -> Tuple[bool, np.ndarray, np.ndarray]:
        """
        Extracts mouth aperture dynamics (mouth openness / mouth aspect ratio) across frames.
        Returns: (mouth_tracked, timestamps_arr, aperture_series)
        """
        if not frames or not timestamps or len(frames) != len(timestamps):
            return False, np.array([]), np.array([])

        aperture_series = []
        valid_ts = []

        for frame, ts, box in zip(frames, timestamps, face_boxes):
            if frame is None or box is None or len(box) != 4:
                continue

            bx, by, bw, bh = box
            img_h, img_w = frame.shape[:2]

            # Oral cavity region: lower 1/3 of the detected face
            mouth_y1 = max(0, by + int(bh * 0.65))
            mouth_y2 = min(img_h, by + int(bh * 0.95))
            mouth_x1 = max(0, bx + int(bw * 0.20))
            mouth_x2 = min(img_w, bx + int(bw * 0.80))

            mouth_crop = frame[mouth_y1:mouth_y2, mouth_x1:mouth_x2]
            if mouth_crop.size == 0 or mouth_crop.shape[0] < 6 or mouth_crop.shape[1] < 6:
                continue

            gray = cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2GRAY) if len(mouth_crop.shape) == 3 else mouth_crop

            # Calculate vertical oral separation via vertical gradient and dark aperture threshold
            sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            vert_separation = float(np.mean(np.abs(sobel_y)))

            # Dark oral cavity interior (open mouth exhibits a dark inner cavity)
            _, dark_cavity = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY_INV)
            cavity_ratio = float(np.mean(dark_cavity > 0))

            # Aperture metric: combined vertical edge energy and inner cavity presence
            aperture = float((vert_separation / 30.0) * 0.6 + cavity_ratio * 0.4)
            aperture_series.append(aperture)
            valid_ts.append(ts)

        if len(aperture_series) < 3:
            return False, np.array([]), np.array([])

        return True, np.array(valid_ts, dtype=np.float32), np.array(aperture_series, dtype=np.float32)

    def analyze_synchronization(
        self,
        video_path: str,
        frames: List[np.ndarray],
        sample_indices: List[int],
        fps: float,
        face_boxes: List[Optional[Tuple[int, int, int, int]]],
        require_deep_model: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes end-to-end audio-visual temporal synchronization analysis.
        Handles audio extraction, VAD, visual mouth tracking, and cross-correlation.
        """
        timestamps = [idx / max(1.0, fps) for idx in sample_indices]

        # 1. Audio stream extraction
        has_audio, audio_samples, audio_msg, status_code = self.extract_audio(video_path)
        if not has_audio or audio_samples is None:
            if status_code == "NO_AUDIO_STREAM":
                return {
                    "analyzed": False,
                    "status": "NOT AVAILABLE — NO AUDIO TRACK",
                    "audio_present": False,
                    "speech_detected": False,
                    "mouth_tracked": False,
                    "temporal_offset_ms": None,
                    "sync_confidence": None,
                    "verdict_support": "NOT_ANALYZED",
                    "reason": "Video container does not contain an audio track.",
                    "details": f"FFmpeg container probe verified absence of audio stream: {audio_msg}",
                    "model_configured": False,
                }
            else:
                return {
                    "analyzed": False,
                    "status": "NOT AVAILABLE — AUDIO EXTRACTION ERROR",
                    "audio_present": False,
                    "speech_detected": False,
                    "mouth_tracked": False,
                    "temporal_offset_ms": None,
                    "sync_confidence": None,
                    "verdict_support": "NOT_ANALYZED",
                    "reason": f"Audio processing engine failed: {audio_msg}",
                    "details": f"Audio extraction or decoding failed on video container: {audio_msg}",
                    "model_configured": False,
                }

        # 2. Voice Activity Detection (VAD)
        has_speech, speech_ratio, audio_t, speech_env = self.detect_speech_activity(audio_samples)
        if not has_speech:
            return {
                "analyzed": False,
                "status": "NOT APPLICABLE — NO SPEECH DETECTED",
                "audio_present": True,
                "speech_detected": False,
                "speech_ratio": speech_ratio,
                "mouth_tracked": False,
                "temporal_offset_ms": None,
                "sync_confidence": None,
                "verdict_support": "NOT_ANALYZED",
                "reason": "Audio track contains ambient noise or silence; no vocal speech patterns detected.",
                "details": f"Acoustic spectral energy across vocal band (300Hz-3400Hz) is below speech threshold (speech ratio: {speech_ratio:.1%}).",
                "model_configured": False,
            }

        # 3. Visual Mouth Tracking
        mouth_tracked, mouth_t, mouth_apertures = self.track_mouth_aperture(frames, timestamps, face_boxes)
        if not mouth_tracked or len(mouth_apertures) < 3:
            return {
                "analyzed": False,
                "status": "INCONCLUSIVE — MOUTH OCCLUDED",
                "audio_present": True,
                "speech_detected": True,
                "speech_ratio": speech_ratio,
                "mouth_tracked": False,
                "temporal_offset_ms": None,
                "sync_confidence": None,
                "verdict_support": "INCONCLUSIVE",
                "reason": "Mouth region could not be continuously tracked across keyframes.",
                "details": "Facial orientation, head turn, or occlusion prevented stable measurement of oral aperture dynamics.",
                "model_configured": False,
            }

        # 4. Cross-Modal Temporal Alignment (Cross-correlation)
        # Interpolate acoustic envelope to visual frame timestamps
        try:
            interp_speech_env = np.interp(mouth_t, audio_t, speech_env)

            # Standardize signals
            std_s = float(np.std(interp_speech_env))
            std_m = float(np.std(mouth_apertures))

            if std_s < 1e-4 or std_m < 1e-4:
                # Flat signal -> stationary mouth or flat audio
                sync_confidence = 0.50
                temporal_offset_ms = 0.0
                verdict_support = "INCONCLUSIVE"
            else:
                norm_s = (interp_speech_env - np.mean(interp_speech_env)) / std_s
                norm_m = (mouth_apertures - np.mean(mouth_apertures)) / std_m

                # Zero-lag Pearson correlation
                r_zero = float(np.mean(norm_s * norm_m))

                # Search lag between -500ms and +500ms
                frame_interval = 1.0 / max(1.0, fps)
                max_lag_frames = max(1, int(0.50 / frame_interval))

                lags = range(-max_lag_frames, max_lag_frames + 1)
                best_lag = 0
                best_corr = r_zero

                for lag in lags:
                    if lag < 0:
                        s_slice = norm_s[:lag]
                        m_slice = norm_m[-lag:]
                    elif lag > 0:
                        s_slice = norm_s[lag:]
                        m_slice = norm_m[:-lag]
                    else:
                        s_slice = norm_s
                        m_slice = norm_m

                    if len(s_slice) >= 3:
                        c = float(np.mean(s_slice * m_slice))
                        if c > best_corr:
                            best_corr = c
                            best_lag = lag

                temporal_offset_ms = round(float(best_lag * frame_interval * 1000.0), 1)
                sync_confidence = round(float(np.clip(max(0.0, best_corr), 0.0, 1.0)), 3)

                # Alignment classification
                if abs(temporal_offset_ms) <= 85.0 and sync_confidence >= 0.45:
                    verdict_support = "IN_SYNC"
                elif abs(temporal_offset_ms) > 180.0 or (sync_confidence < 0.20 and speech_ratio > 0.35):
                    verdict_support = "OUT_OF_SYNC"
                else:
                    verdict_support = "INCONCLUSIVE"

        except Exception as corr_err:
            logger.warning(f"Audio-visual cross-correlation failed: {corr_err}")
            temporal_offset_ms = 0.0
            sync_confidence = 0.50
            verdict_support = "INCONCLUSIVE"

        if require_deep_model:
            status = "UNAVAILABLE — MODEL NOT CONFIGURED"
            reason = "Pre-trained deep phoneme-viseme SyncNet weights not present on disk."
        else:
            status = "ANALYZED"
            reason = f"Acoustic-visual correlation: offset {temporal_offset_ms:+.1f}ms, sync correlation {sync_confidence:.2f}."

        return {
            "analyzed": (status == "ANALYZED"),
            "status": status,
            "audio_present": True,
            "speech_detected": True,
            "speech_ratio": speech_ratio,
            "mouth_tracked": True,
            "temporal_offset_ms": temporal_offset_ms,
            "sync_confidence": sync_confidence,
            "verdict_support": verdict_support,
            "reason": reason,
            "details": (
                f"Evaluated acoustic speech envelope against visual oral aperture dynamics. "
                f"Estimated temporal lag: {temporal_offset_ms:+.1f} ms | Alignment confidence: {sync_confidence:.1%}. "
                f"Speech presence ratio: {speech_ratio:.1%} across sequence."
            ),
            "model_configured": False,
            "model_note": "Acoustic-visual temporal correlation measured empirically. Pre-trained deep phoneme-viseme neural weights (SyncNet) not configured.",
        }
