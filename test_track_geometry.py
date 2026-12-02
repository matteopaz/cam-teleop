import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from track_geometry import PALM_JOINTS, Rectification, _rasterize, _register_cloud, fit_pose, palm_axes


def project(points, k):
    xy = points @ k.T
    return xy[:, :2] / xy[:, 2:3]


def rig_metadata(other_center, wide=0):
    wide_k = [[620., 0., 160.], [0., 620., 120.], [0., 0., 1.]]
    other_k = [[335., 0., 154.], [0., 340., 116.], [0., 0., 1.]]
    r = Rotation.from_euler("xyz", [1, -2, .3], degrees=True).as_matrix()
    t = -r @ other_center
    pose = np.column_stack((r, t)) if wide == 0 else np.column_stack((r.T, -r.T @ t))
    views = [dict(width=320, height=240, K=k) for k in (wide_k, other_k)]
    return dict(views=views if wide == 0 else views[::-1], T_1_from_0_mm=pose), r, t


def box(vertices, faces, center, extent):
    start = len(vertices)
    for zz in (-1, 1):
        for yy in (-1, 1):
            for xx in (-1, 1):
                vertices.append(np.array(center) + np.array(extent) * [xx, yy, zz] / 2)
    for a, b, c, d in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 2, 6, 4),
                       (1, 3, 7, 5), (0, 1, 5, 4), (2, 3, 7, 6)):
        faces.extend(([start + a, start + b, start + c], [start + a, start + c, start + d]))


def example_hand():
    joints = [[0, -30., 0]]
    verts, faces = [], []
    box(verts, faces, [0., -6., 0.], [66., 58., 17.])
    for x, y in ((37, -8), (24, 16), (8, 20), (-8, 18), (-24, 14)):
        for i in range(4):
            joints.append([x, y + 9 * i, -i**1.5])
        box(verts, faces, [x, y + 12., -2.], [10., 29., 10.])
    joints = np.asarray(joints)
    center = joints[PALM_JOINTS].mean(axis=0)
    return joints - center, np.asarray(verts) - center, np.asarray(faces)


class GeometryTest(unittest.TestCase):
    def test_rectification_positive_horizontal_both_orders(self):
        world = np.array([[13., 7., 360.], [-38., 11., 750.]])
        for wide in (0, 1):
            for baseline in ([18., 0., .7], [-18., 0., .7], [0., -19., .8]):
                with self.subTest(wide=wide, baseline=baseline):
                    meta, r, t = rig_metadata(baseline, wide)
                    rig = Rectification(meta, wide)
                    left = rig.points(project(world, rig.K[0]))
                    right = rig.points(project(world @ r.T + t, rig.K[1]), eye=1)
                    np.testing.assert_allclose(left[:, 1], right[:, 1], atol=1e-8)
                    d = left[:, 0] - right[:, 0]
                    np.testing.assert_allclose(rig.f * rig.baseline_mm / d, (world @ rig.rot.T)[:, 2])
                    recovered = np.column_stack(((left - rig.Krect[:2, 2]) / rig.f, np.ones(len(d))))
                    recovered *= (rig.f * rig.baseline_mm / d[:, None])
                    np.testing.assert_allclose(recovered @ rig.rot, world, atol=1e-8)

    def test_scaled_grid_keeps_metric_depth_and_native_camera_rays(self):
        meta, r, t = rig_metadata([-18., 0., .7])
        native = Rectification(meta, 0)
        reduced = native._scaled(.37)
        points = np.array([[9., -4., 175.], [80., 30., 2200.]])
        uv = project(points, native.K[0])
        a = reduced.points(uv)
        b = reduced.points(project(points @ r.T + t, native.K[1]), eye=1)
        np.testing.assert_allclose(a, (native.points(uv) + .5) * .37 - .5, atol=1e-8)
        depth = reduced.f * reduced.baseline_mm / (a[:, 0] - b[:, 0])
        rays = np.column_stack(((a - reduced.Krect[:2, 2]) / reduced.f, np.ones(len(a))))
        np.testing.assert_allclose((rays * depth[:, None]) @ reduced.rot, points, atol=1e-8)

    def test_checkerboard_residual(self):
        from check_rectification import corner_residuals

        x, y = np.meshgrid(np.arange(280), np.arange(200))
        board = 255 * ((x // 40 + y // 40) % 2)
        images = []
        for dx, dy in ((0, 0), (-15, -2)):
            image = np.full((340, 480, 3), 127, np.uint8)
            image[70 + dy:270 + dy, 100 + dx:380 + dx] = board[:, :, None]
            images.append(image)
        k = [[400., 0., 239.5], [0., 400., 169.5], [0., 0., 1.]]
        meta = dict(views=[dict(K=k, width=480, height=340)] * 2,
                    cameras=["AVCaptureDeviceTypeBuiltInWideAngleCamera", "ultrawide"],
                    T_1_from_0_mm=[[1, 0, 0, -18], [0, 1, 0, 0], [0, 0, 1, 0]])
        residual = corner_residuals(meta, images, (6, 4))
        self.assertEqual(residual.shape, (24, 2))
        np.testing.assert_allclose(np.median(residual, axis=0), [15, 2], atol=.1)

    def test_reuse_stereo_region_only_when_it_contains_the_fitted_hand(self):
        meta, _, _ = rig_metadata([-18., 0., 1.])
        rig = Rectification(meta, 0)
        joints, vertices, faces = example_hand()
        vertices = (vertices + [0., 0., 430.]) / 1000
        hand = dict(vertices=vertices, joints=(joints + [0., 0., 430.]) / 1000,
                    uv=project(vertices, rig.K[0]), faces=faces)
        blank = np.zeros((240, 320), np.uint8)
        measured_uv = rig.points(hand['uv'])
        for offset, reuse in ((0, True), (95, False)):
            region = rig.search_region((blank, blank), measured_uv + [0, offset], 64)
            crop = rig.prepare(blank, blank, hand, 64, region)
            self.assertIsNotNone(crop)
            self.assertEqual(crop.left is region.left, reuse)
            self.assertTrue(crop.mask.any())

    def test_nearest_triangle_wins(self):
        uv = np.tile([[1., 1.], [10., 0.], [5., 12.]], (2, 1))
        for nearer in (0, 1):
            z = np.repeat([400. if nearer == 0 else 405., 400. if nearer == 1 else 405.], 3)
            ids, _ = _rasterize(uv, z, np.arange(6).reshape(-1, 3), (14, 14))
            self.assertEqual(ids[4, 4], nearer)

    def fit_fixture(self, angle, fingertip=False, plane_mm=None):
        joints, verts, faces = example_hand()
        meta, _, _ = rig_metadata([-19., 0., 1.])
        rig = Rectification(meta, 0)
        blank = np.zeros((240, 320, 3), np.uint8)
        center = np.array([4., -10., 490.])
        truth = Rotation.from_euler("xyz", [8., angle, 11.], degrees=True).as_matrix()
        initial = Rotation.from_euler("x", -6., degrees=True).as_matrix() @ truth
        initial_center = center + [0., 0., 75.]
        gv = verts @ truth.T + center
        hand = dict(vertices=(verts @ initial.T + initial_center) / 1000,
                    joints=(joints @ initial.T + initial_center) / 1000, faces=faces,
                    uv=project(gv, rig.K[0]), joints2d=project(joints @ truth.T + center, rig.K[0]))
        crop = rig.prepare(blank, blank, hand)
        self.assertIsNotNone(crop)
        rect_uv = rig.points(hand["uv"]) - crop.origin
        rect_z = (gv @ rig.rot.T)[:, 2]
        face, bary = _rasterize(rect_uv, rect_z, faces, crop.mask.shape)
        visible = face >= 0
        if fingertip:
            visible &= np.isin(face, [24, 25, 26, 27])
        vals = np.einsum('ni,ni->n', bary[visible], rect_z[faces[face[visible]]])
        disparity = np.full_like(face, np.nan, dtype=np.float32)
        disparity[visible] = rig.f * rig.baseline_mm / vals
        if plane_mm is not None:
            disparity[visible] = rig.f * rig.baseline_mm / plane_mm
        return fit_pose(crop, disparity), truth @ palm_axes(joints), center

    def test_facing_back_edge_and_fingertip(self):
        for angle in (0, 65, 87, 160):
            with self.subTest(angle=angle):
                result, true_axes, center = self.fit_fixture(angle)
                self.assertTrue(result["valid"], result)
                np.testing.assert_allclose(result["palm_mm"], center, atol=1.8)
                delta = np.asarray(result["orientation"]) @ true_axes.T
                self.assertLess(np.degrees(Rotation.from_matrix(delta).magnitude()), 5)
                np.testing.assert_allclose(np.asarray(result["joints_mm"])[PALM_JOINTS].mean(axis=0),
                                           result["palm_mm"], atol=1e-8)
        result, true_axes, center = self.fit_fixture(0, fingertip=True)
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["confidence"]["orientation"], "model_dependent")
        np.testing.assert_allclose(result["orientation"], true_axes, atol=.01)
        np.testing.assert_allclose(result["palm_mm"], center, atol=1.)

    def test_in_range_background_returns_a_weak_fit(self):
        result, _, _ = self.fit_fixture(0, plane_mm=860.)
        self.assertTrue(result["valid"])
        self.assertEqual(result["reason"], "weak_stereo")
        self.assertLess(result["diagnostics"]["weighted_inlier_fraction"], .5)
        self.assertGreater(result["diagnostics"]["available_samples"], 2000)
        self.assertTrue(np.isfinite(result["joints_mm"]).all())

    def test_robust_absolute_rigid_fit_and_underconstrained_clouds(self):
        rng = np.random.default_rng(73)
        local = rng.uniform(-55, 55, (1000, 3))
        rotation = Rotation.from_euler("xyz", [74, -53, 125], degrees=True).as_matrix()
        palm = np.array([80., -30., 485.])
        target = local @ rotation.T + palm
        target[::8] += [50., -40., 180.]
        rot, xyz = _register_cloud(local, target, np.eye(3), np.full(len(local), 5.), np.ones(len(local)))
        np.testing.assert_allclose(rot, rotation, atol=.002)
        np.testing.assert_allclose(xyz, palm, atol=.2)
        # An exact line can constrain its direction, but leaves the twist ambiguous.
        for n in (1, 2, 15):
            src = np.zeros((n, 3))
            src[:, 0] = np.arange(n) * 5
            dst = src @ rotation.T + palm
            rot, xyz = _register_cloud(src, dst, np.eye(3), np.ones(n), np.ones(n))
            np.testing.assert_allclose(src @ rot.T + xyz, dst, atol=1e-5)
            self.assertAlmostEqual(np.linalg.det(rot), 1.)

    def test_positive_overlapping_disparities_have_no_metric_depth_gate(self):
        for depth in (180., 1800., 6000.):
            result, _, _ = self.fit_fixture(0, plane_mm=depth)
            self.assertTrue(result["valid"])
            self.assertGreater(result["diagnostics"]["available_samples"], 0)
            self.assertAlmostEqual(result["palm_mm"][2], depth, delta=20.)


if __name__ == "__main__":
    unittest.main()
