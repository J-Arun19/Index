import os
import unittest
from backend.api.monitor import validate_stream_url
from backend.utils.report_generator import ReportGenerator

class TestLiveChannelMonitoring(unittest.TestCase):
    def test_ssrf_and_url_validation(self):
        # 1. Localhost and loopback
        valid, san, err, _ = validate_stream_url("http://localhost:8080/live.m3u8")
        self.assertFalse(valid)
        self.assertIn("localhost", err.lower())

        valid, san, err, _ = validate_stream_url("rtsp://127.0.0.1:554/live")
        self.assertFalse(valid)
        self.assertIn("localhost", err.lower())

        # 2. Cloud metadata IP
        valid, san, err, _ = validate_stream_url("http://169.254.169.254/latest/meta-data/")
        self.assertFalse(valid)
        self.assertIn("metadata", err.lower())

        # 3. Private IP ranges (RFC 1918)
        valid, san, err, _ = validate_stream_url("http://10.0.0.1:8080/stream.m3u8")
        self.assertFalse(valid)
        self.assertIn("private internal network", err.lower())

        valid, san, err, _ = validate_stream_url("rtsp://192.168.1.50:554/h264")
        self.assertFalse(valid)
        self.assertIn("private internal network", err.lower())

        # 4. Disallowed protocol
        valid, san, err, _ = validate_stream_url("file:///etc/passwd")
        self.assertFalse(valid)
        self.assertIn("unsupported protocol", err.lower())

        # 5. YouTube URL guidance
        valid, san, err, st = validate_stream_url("https://www.youtube.com/watch?v=live_stream_id")
        self.assertFalse(valid)
        self.assertEqual(st, "youtube")
        self.assertIn("youtube", err.lower())
        self.assertIn("restricted", err.lower())

    def test_credential_sanitization(self):
        valid, san, err, st = validate_stream_url("rtsp://admin:superSecretPassword@8.8.8.8:554/stream1")
        # May or may not connect depending on reachability, but sanitized_url must mask password!
        self.assertNotIn("superSecretPassword", san)
        self.assertIn("***", san)

    def test_source_categorization_and_unsupported_sources(self):
        # 1. Unsupported arbitrary HTTP page without .m3u8
        valid, san, err, st = validate_stream_url("https://example.com/live_landing.html")
        self.assertFalse(valid)
        self.assertEqual(st, "unsupported")
        self.assertIn("unsupported source format", err.lower())

        # 2. Valid HLS path format
        valid_hls, san_hls, err_hls, st_hls = validate_stream_url("https://test-streams.mux.dev/x36xhzz/x36xhzz.m3u8")
        self.assertEqual(st_hls, "hls")

        # 3. YouTube URL format
        valid_yt, san_yt, err_yt, st_yt = validate_stream_url("https://youtu.be/jfKfPfyJRdk")
        self.assertFalse(valid_yt)
        self.assertEqual(st_yt, "youtube")

    def test_surveillance_pdf_report_generation(self):
        session_dict = {
            "session_id": "test_chan_surveillance_001",
            "stream_url": "https://example.com/live/news.m3u8",
            "protocol": "HLS",
            "frames_received": 1420,
            "frames_analyzed": 210,
            "dropped_frames": 1210,
            "deepfake_detections": 1,
            "average_confidence": 76.5,
            "alerts": [
                {
                    "timestamp": "2026-11-13T12:00:15",
                    "verdict": "POSSIBLE MANIPULATION FLAGGED",
                    "confidence": 76.5,
                    "risk_level": "HIGH",
                    "reason": "Corroborated synthetic anomaly across sequential rolling windows."
                }
            ]
        }
        pdf_path = ReportGenerator.generate_monitoring_report(session_dict)
        self.assertTrue(os.path.isfile(pdf_path))
        self.assertGreater(os.path.getsize(pdf_path), 2000)
        try:
            os.remove(pdf_path)
        except OSError:
            pass

if __name__ == "__main__":
    unittest.main()

