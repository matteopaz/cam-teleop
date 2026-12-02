"""Regressions for floating stereo pixels on partially textured fingers."""
import unittest
from types import SimpleNamespace

import numpy as np

from track_geometry import filter_hand_disparity


class DisparityFilterTest(unittest.TestCase):
    def fixture(self):
        y, x = np.indices((110, 175))
        labels = np.full(x.shape, -1, np.int8)
        labels[58:98, 50:145] = 0
        labels[10:59, 52:73] = 4
        labels[14:59, 96:113] = 6
        labels[20:59, 124:142] = 10
        mask = labels >= 0
        offset = .8 * (x - 97) + .24 * (y - 60)
        # Each visible surface has its own depth. The middle finger folds toward the camera.
        offset[labels == 6] -= 95.
        offset[labels == 4] += 55.
        # Residual global tilt and local finger-flexion error are deliberately absent from the mesh.
        depth = 480 + offset + .12 * (x - 96) + np.where(labels == 6, 15., 0.)
        raw = np.where(mask, 24000. / depth, np.nan).astype(np.float32)
        interior = mask & (y % 2 == 0) & (x % 2 == 0)
        crop = SimpleNamespace(mask=mask, surface_z_offset=offset.astype(np.float32),
                               surface_region=labels, pixel_xy=np.column_stack((x[interior], y[interior])),
                               right_valid=np.ones_like(mask),
                               rig=SimpleNamespace(f=800., baseline_mm=30.))
        return crop, raw

    def test_isolated_spike_coherent_digit_island_and_tilted_surfaces(self):
        crop, raw = self.fixture()
        raw[73, 87] = 32.  # In-range spike with immediately adjacent correct surface.
        raw[28:43, 127:139] = 28.  # Smooth floating region on the last finger.
        raw[70:73, 111:114] = np.nan
        unchanged = raw.copy()
        clean, stats = filter_hand_disparity(crop, raw)
        self.assertTrue(stats["surface_consensus_available"])
        self.assertGreater(stats["rejected_local"], 0)
        self.assertGreater(stats["rejected_surface"], 100)
        self.assertTrue(np.isnan(clean[73, 87]))
        self.assertTrue(np.isnan(clean[28:43, 127:139]).all())
        self.assertTrue(np.isnan(clean[70:73, 111:114]).all())
        # A real depth separation greater than 100 mm stays intact when explained by articulation.
        for region in (0, 4, 6):
            legitimate = (crop.surface_region == region) & np.isfinite(raw)
            legitimate &= np.arange(raw.shape[1])[None, :] >= np.ceil(raw)
            legitimate[73, 87] = False
            self.assertGreater(np.isfinite(clean[legitimate]).mean(), .99)
        kept = np.isfinite(clean)
        np.testing.assert_array_equal(clean[kept], raw[kept])
        np.testing.assert_array_equal(raw, unchanged)

    def test_no_support_across_silhouette_or_occluded_finger(self):
        crop, raw = self.fixture()
        raw[:] = np.nan
        raw[30, 71] = 47.
        # A second finger touches the first in projection but cannot vote for its pixel.
        crop.surface_region[28:33, 72] = 6
        raw[28:33, 72] = 47.
        clean, stats = filter_hand_disparity(crop, raw)
        self.assertTrue(np.isnan(clean[30, 71]))
        self.assertFalse(stats["surface_consensus_available"])
        # Locations in the gap stay missing even when the input matcher bridged the gap.
        raw[30:40, 77:90] = 47.
        clean, _ = filter_hand_disparity(crop, raw)
        self.assertTrue(np.isnan(clean[30:40, 77:90]).all())

    def test_distant_stereo_and_no_overlap(self):
        crop, raw = self.fixture()
        raw[:] = np.where(crop.mask, 20., np.nan)
        clean, stats = filter_hand_disparity(crop, raw)
        self.assertTrue(np.isfinite(clean).any())  # 1200 mm
        raw[crop.mask] = 200.  # Outside this fixture's stereo overlap.
        clean, stats = filter_hand_disparity(crop, raw)
        self.assertFalse(np.isfinite(clean).any())
        self.assertGreater(stats["rejected_range_or_overlap"], 0)
        self.assertFalse(stats["surface_consensus_available"])


if __name__ == "__main__":
    unittest.main()
