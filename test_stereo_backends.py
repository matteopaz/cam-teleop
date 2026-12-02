"""Crop-coordinate and forward/reverse convention regressions for the two stereo methods."""
import os
import unittest

try:
    import cv2
    import numpy as np
    from stereo_backends import StereoMatcher
except ModuleNotFoundError as exc:
    if exc.name not in {"cv2", "numpy"}:
        raise
    StereoMatcher = None


@unittest.skipIf(StereoMatcher is None, "Requires tracker dependencies")
class StereoDisparityTest(unittest.TestCase):
    def check_shift(self, method):
        # Odd image width, fractional displacement and a right-image occlusion.
        h, w, shift = 128, 247, 10.5
        noise = np.random.default_rng(1234).integers(0, 256, (h, w, 3), dtype=np.uint8)
        left = cv2.GaussianBlur(noise, (3, 3), 0)
        right = cv2.warpAffine(left, np.float32([[1, 0, -shift], [0, 1, 0]]), (w, h))
        disparity = StereoMatcher(method).compute(left, right, 31)
        self.assertEqual(disparity.shape, (h, w))
        self.assertEqual(disparity.dtype, np.float32)
        interior = disparity[8:-8, 40:-40]
        self.assertGreater(np.isfinite(interior).mean(), 0.75)
        self.assertLess(abs(np.nanmedian(interior) - shift), 0.75)
        self.assertTrue(np.isnan(disparity[:, 0]).all())

    def test_sgbm_subpixel_and_coordinates(self):
        self.check_shift("classical")

    def test_full_overlap_search_reaches_large_and_subpixel_shifts(self):
        matcher = StereoMatcher("classical")
        h, w = 100, 801
        noise = np.random.default_rng(12).integers(0, 256, (h, w, 3), dtype=np.uint8)
        left = cv2.GaussianBlur(noise, (3, 3), .6)
        mask = np.zeros((h, w), bool)
        mask[20:-20, 500:700] = True
        for shift in (1.5, 320.5):
            right = cv2.warpAffine(left, np.float32([[1, 0, -shift], [0, 1, 0]]), (w, h))
            disp = matcher.compute(left, right, w-1, mask)[mask]
            self.assertGreater(np.isfinite(disp).mean(), .75)
            self.assertAlmostEqual(float(np.nanmedian(disp)), shift, delta=.65)

    @unittest.skipUnless(os.getenv("CAMTELEOP_TEST_NEURAL") == "1", "Uses the 3.3 GB neural checkpoint")
    def test_foundation_subpixel_and_coordinates(self):
        self.check_shift("neural")


if __name__ == "__main__":
    unittest.main()
