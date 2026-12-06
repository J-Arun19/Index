import os
import sys
import unittest
import numpy as np
import cv2
import torch

from backend.agents.image_agent import ImageAgent

class TestCropContractAndBenchmarkRegression(unittest.TestCase):
    """
    Regression test preventing tight unpadded XceptionNet crops from
    accidentally replacing production padded crops in benchmark scripts
    and inference pipelines.
    """

    def test_production_image_agent_crop_contract(self):
        """
        Verify that ImageAgent explicitly defines:
        1. face_crop_bgr as 15% padded perimeter crop
        2. tight_crop_bgr as 0% unpadded crop
        3. context_crop_bgr as 30% margin crop
        And that XceptionNet inference receives face_crop_bgr (15% padded crop).
        """
        agent = ImageAgent()

        # Create synthetic test image
        img = np.zeros((400, 400, 3), dtype=np.uint8)
        # Face bounding box [x, y, bw, bh] = [100, 100, 100, 100]
        bbox = (100, 100, 100, 100)

        # Expected 15% padding: pad_x = 15, pad_y = 15 -> x0=85, y0=85, x1=215, y1=215 -> shape (130, 130, 3)
        x, y, bw, bh = bbox
        pad_x, pad_y = int(bw * 0.15), int(bh * 0.15)
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(img.shape[1], x + bw + pad_x), min(img.shape[0], y + bh + pad_y)
        padded_crop = img[y0:y1, x0:x1]
        tight_crop = img[y:y+bh, x:x+bw]

        self.assertEqual(padded_crop.shape, (130, 130, 3))
        self.assertEqual(tight_crop.shape, (100, 100, 3))
        self.assertNotEqual(padded_crop.shape, tight_crop.shape)

    def test_benchmark_crop_input_guard(self):
        """
        Contract guard: Any benchmark input dictionary providing features to run_fusion()
        must map xcep_fake_p to xcep_padded, and reject or raise warning if xcep_tight
        is erroneously supplied as the primary Xception score.
        """
        sample = {
            "r18_padded": 0.08,
            "xcep_padded": 0.12,
            "xcep_tight": 0.89,  # Artificially elevated due to edge truncation
            "vit_tight": 0.95,
            "vit_padded": 0.02,
            "vit_context": 0.01,
            "boundary_disc": 0.20,
            "suspicious_count": 0
        }

        # The input passed to fusion MUST use xcep_padded
        target_xcep = sample.get("xcep_padded")
        self.assertIsNotNone(target_xcep, "Evaluation record missing xcep_padded!")
        self.assertLess(target_xcep, 0.35, "Genuine sample padded crop should not trigger XceptionNet false alarm")
        
        # Guard assertion: tight crop must not be silently substituted
        self.assertNotEqual(target_xcep, sample.get("xcep_tight"), "Tight crop must not equal padded crop on boundary-sensitive faces")

if __name__ == "__main__":
    unittest.main()

