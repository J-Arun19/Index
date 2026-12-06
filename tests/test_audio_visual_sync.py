import os
import unittest
import numpy as np
from backend.forensics.audio_visual_sync import AudioVisualSyncAnalyzer


class TestAudioVisualSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = AudioVisualSyncAnalyzer()
        cls.video_865 = "backend/uploads/9e916397-9a7f-40d5-af13-63c1bc5007ec_865.mp4"
        cls.video_panther = "backend/uploads/46e22f6e-92fa-4765-86aa-add11dcb6dd4_panther.mp4"
        cls.video_speech = "backend/uploads/test_speech_dialogue.mp4"

    def test_ffmpeg_discovery(self):
        self.assertIsNotNone(self.analyzer.ffmpeg_path, "FFmpeg binary must be discovered via system or imageio_ffmpeg.")
        self.assertTrue(os.path.isfile(self.analyzer.ffmpeg_path), f"FFmpeg path is not a file: {self.analyzer.ffmpeg_path}")

    def test_no_audio_stream_865(self):
        if not os.path.exists(self.video_865):
            self.skipTest("865.mp4 upload not found")
        res = self.analyzer.analyze_synchronization(
            video_path=self.video_865,
            frames=[],
            sample_indices=[],
            fps=25.0,
            face_boxes=[],
        )
        self.assertEqual(res["status"], "NOT AVAILABLE — NO AUDIO TRACK")
        self.assertFalse(res["audio_present"])
        self.assertIn("Container has no audio stream", res["details"])

    def test_audio_present_no_speech_panther(self):
        if not os.path.exists(self.video_panther):
            self.skipTest("panther.mp4 upload not found")
        res = self.analyzer.analyze_synchronization(
            video_path=self.video_panther,
            frames=[],
            sample_indices=[],
            fps=30.0,
            face_boxes=[],
        )
        self.assertEqual(res["status"], "NOT APPLICABLE — NO SPEECH DETECTED")
        self.assertTrue(res["audio_present"])
        self.assertFalse(res["speech_detected"])

    def test_audio_extraction_error_missing_file(self):
        res = self.analyzer.analyze_synchronization(
            video_path="backend/uploads/non_existent_dummy_file.mp4",
            frames=[],
            sample_indices=[],
            fps=25.0,
            face_boxes=[],
        )
        self.assertEqual(res["status"], "NOT AVAILABLE — AUDIO EXTRACTION ERROR")
        self.assertFalse(res["audio_present"])
        self.assertIn("Video file not found", res["reason"])

    def test_audio_speech_dialogue(self):
        if not os.path.exists(self.video_speech):
            self.skipTest("test_speech_dialogue.mp4 not found")
        dummy_frame = np.ones((720, 1280, 3), dtype=np.uint8) * 128
        frames = [dummy_frame for _ in range(5)]
        indices = [0, 25, 50, 75, 100]
        boxes = [(300, 200, 400, 400) for _ in range(5)]
        res = self.analyzer.analyze_synchronization(
            video_path=self.video_speech,
            frames=frames,
            sample_indices=indices,
            fps=25.0,
            face_boxes=boxes,
        )
        self.assertEqual(res["status"], "ANALYZED")
        self.assertTrue(res["audio_present"])
        self.assertTrue(res["speech_detected"])
        self.assertGreater(res["speech_ratio"], 0.20)


if __name__ == "__main__":
    unittest.main()

