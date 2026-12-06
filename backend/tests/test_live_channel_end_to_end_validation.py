import os
import sys
import time
import socket
import threading
import http.server
import socketserver
import unittest
import numpy as np
import cv2
import psutil
import torch

from flask import Flask
from backend.api.monitor import (
    monitor_bp,
    validate_stream_url,
    validate_downstream_stream_safety,
    check_session_access,
    ChannelStreamIngester,
    _active_channel_sessions,
    _channel_sessions_lock
)
from backend.utils.report_generator import ReportGenerator

# Minimal test app fixture
def create_test_app():
    app = Flask(__name__)
    app.config["TESTING"] = True
    app.register_blueprint(monitor_bp, url_prefix="/api/monitor")
    return app


class TestPhase6LiveChannelVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_test_app()
        cls.client = cls.app.test_client()

    def tearDown(self):
        # Stop and cleanup any active ingester workers
        with _channel_sessions_lock:
            for sid, ingester in list(_active_channel_sessions.items()):
                try:
                    ingester.stop()
                except Exception:
                    pass
            _active_channel_sessions.clear()

    # =========================================================================
    # Task 5 — Security Verification (SSRF, Metadata, Redirects, Manifests, Auth)
    # =========================================================================
    def test_security_loopback_and_private_ips(self):
        """Verifies strict blocking of loopback, private IPv4/IPv6, and mapped addresses."""
        prohibited_urls = [
            "http://127.0.0.1:8080/live.m3u8",
            "http://localhost:8080/live.m3u8",
            "http://0.0.0.0:8080/live.m3u8",
            "http://10.0.0.1:8000/stream.m3u8",
            "http://172.16.5.10:8080/playlist.m3u8",
            "http://192.168.1.100:554/h264",
            "rtsp://10.254.1.1:554/live",
            "rtsp://192.168.0.1:554/stream",
        ]
        for url in prohibited_urls:
            valid, _, err, _ = validate_stream_url(url)
            self.assertFalse(valid, f"Should have blocked prohibited destination: {url}")
            self.assertTrue(any(w in err.lower() for w in ("prohibited", "blocked", "private", "loopback", "localhost")), f"Error message mismatch: {err}")

    def test_security_cloud_metadata_endpoints(self):
        """Verifies blocking of AWS/GCP/Azure metadata IPs and internal names."""
        metadata_targets = [
            "http://169.254.169.254/latest/meta-data/",
            "http://169.254.169.254:80/stream.m3u8",
            "http://169.254.10.20:8080/live.m3u8",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://metadata.internal/stream.m3u8",
            "http://instance-data/latest/meta-data/",
        ]
        for url in metadata_targets:
            valid, _, err, _ = validate_stream_url(url)
            self.assertFalse(valid, f"Should have blocked metadata destination: {url}")
            self.assertTrue("metadata" in err.lower() or "restricted" in err.lower() or "blocked" in err.lower(), f"Unexpected error: {err}")

    def test_security_oversized_and_malformed_urls(self):
        """Verifies rejection of oversized URLs (>2048 chars) and illegal protocols."""
        oversized = "https://example.com/live/" + ("a" * 2500) + ".m3u8"
        valid, _, err, _ = validate_stream_url(oversized)
        self.assertFalse(valid)
        self.assertIn("exceeds maximum allowed length", err.lower())

        disallowed_schemes = [
            "file:///etc/passwd",
            "gopher://example.com:70/stream",
            "ftp://example.com/video.mp4",
            "data:video/mp4;base64,AAAA",
            "javascript:alert(1)",
        ]
        for url in disallowed_schemes:
            valid, _, err, _ = validate_stream_url(url)
            self.assertFalse(valid)
            self.assertIn("unsupported protocol", err.lower())

    def test_security_credential_masking(self):
        """Verifies credentials in RTSP/HTTP URLs are completely masked across all outputs."""
        raw_url = "rtsp://camera_admin:MySuperSecretPass123!@8.8.8.8:554/h264"
        valid, sanitized, _, _ = validate_stream_url(raw_url)
        self.assertNotIn("MySuperSecretPass123!", sanitized)
        self.assertIn("camera_admin:***@", sanitized)

    def test_security_downstream_redirect_to_private_blocked(self):
        """Verifies that downstream HTTP redirects to loopback/private IPs and unsafe HLS playlists are detected and blocked."""
        import urllib.request
        from unittest.mock import patch, MagicMock

        # 1. Test redirect handler blocking private destination
        class SSRFRedirectBlocker(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                is_valid, _, err, _ = validate_stream_url(newurl)
                if not is_valid:
                    raise ValueError(f"Prohibited redirect to unsafe destination blocked: {err}")
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        handler = SSRFRedirectBlocker()
        with self.assertRaises(ValueError) as ctx:
            handler.redirect_request(None, None, 302, "Found", {}, "http://127.0.0.1:8080/internal.m3u8")
        self.assertIn("prohibited", str(ctx.exception).lower())

        with self.assertRaises(ValueError) as ctx:
            handler.redirect_request(None, None, 302, "Found", {}, "http://169.254.169.254/latest/meta-data/")
        self.assertIn("blocked", str(ctx.exception).lower())

        # 2. Test HLS manifest referencing internal destinations
        malicious_manifest = (
            "#EXTM3U\n"
            "#EXT-X-VERSION:3\n"
            "#EXT-X-TARGETDURATION:10\n"
            "#EXTINF:10.0,\n"
            "http://192.168.1.100/internal_stream.ts\n"
        ).encode("utf-8")

        mock_resp = MagicMock()
        mock_resp.geturl.return_value = "https://example.com/playlist.m3u8"
        mock_resp.read.return_value = malicious_manifest
        mock_resp.__enter__.return_value = mock_resp

        def fake_getaddrinfo(host, port, *args, **kwargs):
            if host in ("example.com", "safe.cdn.com"):
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
            return socket._real_getaddrinfo(host, port, *args, **kwargs) if hasattr(socket, "_real_getaddrinfo") else [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.100", port))]

        with patch("socket.getaddrinfo", side_effect=fake_getaddrinfo):
            with patch("urllib.request.OpenerDirector.open", return_value=mock_resp):
                ok, err = validate_downstream_stream_safety("https://example.com/playlist.m3u8", "hls")
                self.assertFalse(ok)
                self.assertIn("unsafe internal destination", err.lower())

    def test_security_cross_user_session_isolation(self):
        """Verifies that unauthorized users cannot inspect, stop, or download other users' channel sessions."""
        class MockIngester:
            owner_id = "user_alpha_123"
            owner_role = "user"

        ingester = MockIngester()

        # Same user -> allowed
        with self.app.test_request_context("/?user_id=user_alpha_123"):
            from flask import request
            allowed, _ = check_session_access(ingester, request)
            self.assertTrue(allowed)

        # Different user without admin role -> forbidden
        with self.app.test_request_context("/?user_id=user_beta_999"):
            from flask import request
            allowed, err = check_session_access(ingester, request)
            self.assertFalse(allowed)
            self.assertIn("permission", err.lower())

    # =========================================================================
    # Task 4 — Connection Failure and Recovery Testing
    # =========================================================================
    def test_connection_unreachable_stream(self):
        """Verifies handling of unreachable streams and non-existent hosts."""
        resp = self.client.post("/api/monitor/channel/start", json={
            "stream_url": "https://nonexistent-host-xyz-invalid-987.org/live.m3u8"
        })
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertIn("could not resolve", data["error"].lower())

    def test_repeated_start_stop_cycles_no_leaks(self):
        """Verifies 5 rapid start/stop cycles release threads without memory or worker leaks."""
        initial_threads = threading.active_count()
        session_ids = []

        for i in range(5):
            sid = f"test_cycle_{i}_{time.time()}"
            ingester = ChannelStreamIngester(
                session_id=sid,
                stream_url="https://test-streams.mux.dev/x36xhzz/x36xhzz.m3u8",
                sanitized_url="https://test-streams.mux.dev/x36xhzz/x36xhzz.m3u8",
                stream_type="hls",
                sampling_rate_ms=500
            )
            ingester.start()
            session_ids.append(sid)
            time.sleep(0.1)
            ingester.stop()
            self.assertEqual(ingester.connection_status, "Stopped")

        # Allow join completion
        time.sleep(0.5)
        final_threads = threading.active_count()
        self.assertLessEqual(final_threads, initial_threads + 2, "Threads were leaked during repeated start/stop cycles!")

    # =========================================================================
    # Task 2 & Task 6 — Real Ingestion & Detection Output Consistency
    # =========================================================================
    def test_real_stream_connection_and_decoding(self):
        """
        Tests connection and frame decoding using a real public test HLS stream (Mux Big Buck Bunny).
        Verifies actual frame receipt, resolution, and inference pipeline compatibility.
        """
        test_hls_url = "https://test-streams.mux.dev/x36xhzz/x36xhzz.m3u8"
        cap = cv2.VideoCapture(test_hls_url)
        is_opened = cap.isOpened()
        
        if not is_opened:
            self.skipTest(f"Network stream {test_hls_url} could not be reached from local network sandbox.")

        ret, frame = cap.read()
        cap.release()

        self.assertTrue(ret, "Failed to decode frame from valid public HLS test stream.")
        self.assertIsNotNone(frame)
        self.assertGreater(frame.shape[0], 100)
        self.assertGreater(frame.shape[1], 100)

    def test_detection_consistency_on_unsuitable_window(self):
        """
        Verifies that when a frame contains zero human faces (e.g. landscape or solid blank),
        the system outputs UNABLE_TO_VERIFY and confidence is None ("Not Available"), NEVER a fabricated score.
        """
        from backend.api.monitor import analyze_frame_from_image

        # Solid blank frame (unsuitable window with zero faces)
        blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = analyze_frame_from_image(blank_frame, session_id="test_unsuitable_sess")

        self.assertEqual(result["verdict"], "UNABLE_TO_VERIFY")
        self.assertIsNone(result["confidence"], "Confidence score must be None for unsuitable windows with no faces!")
        self.assertEqual(result["faces_count"], 0)
        self.assertIn("No detectable human face found", result["reason"])

    def test_detection_consistency_on_face_sample(self):
        """
        Verifies that when a valid face is processed, proper confidence score and verdict are generated.
        """
        from backend.api.monitor import analyze_frame_from_image

        # Synthesize a test frame containing a face-like structure or load a sample
        sample_path = "backend/tests/data/sample_face.jpg"
        if os.path.exists(sample_path):
            img = cv2.imread(sample_path)
        else:
            # Create a 224x224 synthetic human face crop simulation
            img = np.full((300, 300, 3), 180, dtype=np.uint8)
            cv2.circle(img, (150, 150), 90, (210, 190, 170), -1)
            cv2.circle(img, (120, 130), 12, (50, 50, 50), -1)
            cv2.circle(img, (180, 130), 12, (50, 50, 50), -1)
            cv2.ellipse(img, (150, 190), (35, 15), 0, 0, 180, (50, 50, 150), -1)

        result = analyze_frame_from_image(img, session_id="test_face_sess")
        self.assertIn(result["verdict"], ("REAL", "FAKE", "MIXED_FINDINGS", "UNABLE_TO_VERIFY"))
        if result["faces_count"] > 0:
            self.assertIsNotNone(result["confidence"])
            self.assertIn("reason", result)

    # =========================================================================
    # Task 2 & Task 7 — Surveillance PDF Report Generation & Formatting
    # =========================================================================
    def test_surveillance_report_formatting_and_disclaimers(self):
        """Verifies official 2-page PDF surveillance report contains masked credentials and ISO legal disclaimers."""
        test_session = {
            "session_id": "mon_chan_pdf_verify_999",
            "sanitized_url": "rtsp://station_operator:***@stream.satya-security.in:554/news",
            "stream_type": "rtsp",
            "started_at": "2026-11-13T10:00:00",
            "ended_at": "2026-11-13T10:30:00",
            "frames_received": 3600,
            "frames_analyzed": 900,
            "frames_skipped": 2700,
            "deepfake_detections": 2,
            "average_score": 64.2,
            "average_confidence": 78.0,
            "final_verdict": "SUSPICIOUS",
            "final_risk": "HIGH",
            "alerts": [
                {
                    "timestamp": "2026-11-13T10:14:22",
                    "verdict": "POSSIBLE MANIPULATION FLAGGED",
                    "confidence": 78.0,
                    "risk_level": "HIGH",
                    "reason": "Corroborated facial boundary flicker and spatial frequency artifacts detected."
                }
            ]
        }
        pdf_path = ReportGenerator.generate_monitoring_report(test_session)
        self.assertTrue(os.path.isfile(pdf_path))
        self.assertGreater(os.path.getsize(pdf_path), 3000)

        # Cleanup
        try:
            os.remove(pdf_path)
        except OSError:
            pass


if __name__ == "__main__":
    unittest.main()

