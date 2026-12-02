"""Regression checks for metric mesh placement and mapping to native pixels."""
import unittest

import cv2
import numpy as np

from hand_model import HandModel, _project, requires_full_hand, _spatial_blocks, _right_detection, _wilor_articulation, _wilor_translation


class HandModelGeometryTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[820., 0., 310.], [0., 740., 230.], [0., 0., 1.]])
        self.local = np.random.default_rng(13).uniform(-.04, .04, (21, 3))
        self.origin = np.array([.021, -.014, .42])

    def test_metric_translation_uses_delivered_intrinsics(self):
        pixels = _project(self.local + self.origin, self.K)
        np.testing.assert_allclose(_wilor_translation(self.local, pixels, self.K),
                                   self.origin, atol=1e-8)

    def test_removing_letterbox_rows_preserves_native_landmarks(self):
        square = np.zeros((1, 69, 1), np.float32)
        square[0, :6, 0] = [180, 220, 55, 61, .03, .91]
        pts = square[0, 6:, 0].reshape(21, 3)
        pts[:, 0] = np.arange(21) + 170
        pts[:, 1] = np.arange(21) + 210
        rectangular = square.copy()
        rectangular[0, 1, 0] -= 96
        rectangular[0, 7::3, 0] -= 96
        reference = _right_detection(square, (1080, 1920))
        actual = _right_detection(rectangular, (1080, 1920), 320)
        for a, b in zip(actual, reference):
            np.testing.assert_allclose(a, b)

    def test_uncertain_or_truncated_hands_keep_the_full_image_grid(self):
        from unittest.mock import patch
        im = np.full((480, 640, 3), 125, np.uint8)
        box = np.array([320., 240., 750.])
        pts = np.tile([320., 240.], (21, 1))
        with patch.dict('os.environ', {'CAMTELEOP_WILOR_FULL_GRID': '0'}):
            self.assertFalse(requires_full_hand(im, (box, pts, .9)))
            self.assertTrue(requires_full_hand(im, (box, pts, .5)))
            self.assertTrue(requires_full_hand(im, (box / 2, pts, .9)))
            self.assertTrue(requires_full_hand(im, (box, pts - [319, 0], .9)))
            self.assertTrue(requires_full_hand(im - 100, (box, pts, .9)))
        with patch.dict('os.environ', {'CAMTELEOP_WILOR_FULL_GRID': '1'}):
            self.assertTrue(requires_full_hand(im, (box, pts, .9)))

    def test_spatial_attention_preserves_mass_and_order_of_identical_background_patches(self):
        import mlx.core as mx
        from types import SimpleNamespace
        from wilor_mlx.vit import Block

        mx.random.seed(32)
        blocks = [Block(32, 4) for _ in range(6)]
        for block in blocks:
            block.set_dtype(mx.float16)
        rng = np.random.default_rng(3)
        tokens = rng.normal(size=(1, 210, 32)).astype(np.float16)
        background = rng.normal(size=(4, 3, 32)).astype(np.float16)
        for y in range(16):
            for x in range(12):
                if not (4 <= y < 12 and 2 <= x < 10):
                    tokens[:, 18 + 12*y + x] = background[y//4, x//4]
        def apply(layers):
            value = mx.array(tokens)
            for layer in layers:
                value = layer(value)
            return np.asarray(value).astype(float)
        expected = apply(blocks)
        backbone = SimpleNamespace(blocks=blocks)
        _spatial_blocks(backbone)
        np.testing.assert_allclose(apply(backbone.blocks), expected, atol=.02, rtol=.01)

    def test_wilor_builds_local_articulation_from_joint_rotations_and_shape(self):
        import mlx.core as mx
        from scipy.spatial.transform import Rotation
        from track_geometry import PALM_JOINTS

        # Fake only the MANO skinning call so its inputs and resulting frame are observable.
        angles = np.linspace(-.6, .6, 45).reshape(15, 3)
        shape = mx.zeros((1, 10))
        seed = Rotation.from_euler('xyz', [18, 100, -30], degrees=True).as_matrix()
        matrices = Rotation.from_rotvec(angles).as_matrix().astype(np.float32)
        prediction = {'hand_pose': mx.array(matrices[None]), 'betas': shape,
                      'global_orient': mx.array(seed.astype(np.float32)[None, None])}
        def mano(global_orient, hand_pose, betas):
            np.testing.assert_allclose(np.asarray(global_orient)[0, 0], np.eye(3))
            np.testing.assert_allclose(np.asarray(hand_pose)[0], Rotation.from_rotvec(angles).as_matrix(), atol=1e-6)
            self.assertIs(betas, shape)
            return mx.array(self.local[None, :3]), mx.array(self.local[None])
        joints, verts = _wilor_articulation(prediction, mano)
        expected = (self.local - self.local[PALM_JOINTS].mean(axis=0)) @ seed.T
        np.testing.assert_allclose(joints, expected, atol=1e-7)
        np.testing.assert_allclose(verts, expected[:3], atol=1e-7)

    def test_observed_joints_and_mesh_redistort_to_the_native_grid(self):
        xyz = self.local + self.origin
        observed = _project(xyz, self.K) + np.array([2., -3.])
        right = dict(is_right=True, score=.8, joints3d=xyz, verts3d=xyz, joints2d=observed)
        left = {**right, "is_right": False, "score": .99}
        hand = HandModel.__new__(HandModel)
        hand.kind, hand.name, hand.faces = "fah-l", "test", np.array([[0, 1, 2]])
        hand._map_key = None
        hand.model = lambda image, K: [left, right]
        D = np.array([.1, -.02, 0., .003, 0.])
        result = hand.estimate(np.zeros((480, 640, 3), np.uint8), self.K, D)
        self.assertEqual(result["score"], .8)
        expected = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), self.K, D)[0][:, 0]
        np.testing.assert_allclose(result["uv"], expected)
        undistorted = cv2.undistortPoints(result["joints2d"][:, None], self.K, D, P=self.K)
        np.testing.assert_allclose(undistorted[:, 0], observed)
        hand.model = lambda image, K: [left]
        self.assertIsNone(hand.estimate(np.zeros((480, 640, 3), np.uint8), self.K))
