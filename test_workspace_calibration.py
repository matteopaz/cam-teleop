import json
import unittest
from urllib.request import Request, urlopen

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from track_preview import Preview, calibration_image, playground_pose
from workspace_calibration import WorkspaceCalibration


class Gesture:
    """Known stereo rig and right hand, with independent 3D motion about the baseline midpoint."""
    def __init__(self, wide=0, roll=0., legacy=False):
        self.cal = WorkspaceCalibration()
        self.cal.start()
        self.pts = 0.
        self.wide = wide
        self.legacy = legacy
        other = np.array([32., -12., 4.])
        self.mid = other / 2
        r = Rotation.from_euler('xyz', [2., -4., 1.], degrees=True).as_matrix()
        t = -r @ other
        stereo = np.column_stack((r, t)) if wide == 0 else np.column_stack((r.T, other))
        baseline = other / np.linalg.norm(other)
        optical = np.array([0., 0., 1.]) + r.T @ [0., 0., 1.]
        normal = optical - baseline * (baseline @ optical)
        self.target = self.mid + 750 * normal / np.linalg.norm(normal)
        self.k = np.array([[650., 0., 320.], [0., 655., 240.], [0., 0., 1.]])
        view = dict(K=self.k.tolist(), width=640, height=480)
        self.meta = dict(views=[view, view], T_1_from_0_mm=stereo.tolist())
        mount = Rotation.from_euler('z', roll, degrees=True)
        elevation = np.deg2rad(18)
        self.g = mount.apply([0., np.cos(elevation), -np.sin(elevation)])
        self.hinge = mount.apply([1., 0., 0.])
        self.forward = .6 * self.hinge + .8 * np.cross(self.g, self.hinge)
        self.right = np.cross(self.forward, -self.g)

    def frame(self, offset=(0., 0., 0.), tilt=0., palm_angle=0., curled=False, support=True, motion=True):
        self.pts += .05
        turn = Rotation.from_rotvec(self.hinge * np.deg2rad(tilt))
        gravity = turn.inv().apply(self.g)
        meta = dict(self.meta, pitchDeg=float(np.rad2deg(np.arcsin(-gravity[2]))),
                    motionOffsetMs=2 if motion else 70)
        if not self.legacy:
            meta['gravityCamera'] = gravity.tolist()
        center = self.mid + turn.inv().apply(self.target + offset - self.mid)
        # For a palm-down right hand, the little-to-index direction is -workspace X.
        hand = turn.inv() * Rotation.from_rotvec(self.forward * np.deg2rad(palm_angle))
        axes = hand.apply([-self.right, self.forward, self.g]).T
        across, forward = axes[:, 0], axes[:, 1]
        joints = np.tile(center, (21, 1))
        joints[0] -= 32 * forward
        for finger, base in enumerate((5, 9, 13, 17)):
            lengths = [0, 17, 9, 2] if curled else [0, 17, 32, 47]
            for i, length in enumerate(lengths):
                joints[base + i] += (8 + length) * forward + (24 - 16 * finger) * across
        fit = dict(valid=True, confidence={'position': 'supported' if support else 'weak'},
                   palm_mm=center.tolist(), orientation=axes.tolist(), joints_mm=joints.tolist(),
                   vertices_mm=joints[5:8].tolist(), model_rotation=np.eye(3).tolist())
        result = dict(wide_index=self.wide, placement_method='classical', methods={'classical': fit}, sequence=round(self.pts * 20))
        self.cal.update(meta, result, None, self.pts)
        return result

    def hold(self):
        for _ in range(45):
            self.frame()
        assert self.cal.stage == 'forward'

    def straight(self, distance=150):
        for d in range(0, distance + 1, 6):
            self.frame(d * self.forward, tilt=d / 25)
        assert self.cal.stage == 'forward'


class WorkspaceTests(unittest.TestCase):
    def test_both_eye_orders_and_signed_axes_with_pitch_during_and_after_stroke(self):
        for wide, roll, legacy in ((0, 0, True), (1, 165., False), (0, 90., False)):
            with self.subTest(wide=wide, roll=roll, legacy=legacy):
                g = Gesture(wide, roll, legacy)
                status = g.frame()['workspace_calibration']
                self.assertAlmostEqual(status['depth_mm'], 750)
                projected = g.k @ g.target
                np.testing.assert_allclose(status['target_px'], projected[:2] / projected[2])
                g.hold()
                g.straight()
                g.frame(150 * g.forward + 100 * g.right)  # an isolated bad depth/position
                for _ in range(6):
                    g.frame(150 * g.forward)
                self.assertEqual(g.cal.stage, 'forward')
                for _ in range(7):
                    result = g.frame(150 * g.forward + 80 * g.right)
                self.assertEqual(result['workspace_calibration']['stage'], 'ready')
                for angle in (0., 25., -32.):
                    result = g.frame(25 * g.right + 115 * g.forward + 14 * g.g, tilt=angle)
                    transform = np.array(result['T_workspace_from_camera_mm'])
                    rotation = transform[:3, :3]
                    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-10)
                    self.assertAlmostEqual(np.linalg.det(rotation), 1)
                    fit = result['methods']['classical']
                    world = fit['workspace']
                    np.testing.assert_allclose(world['palm_mm'], [25, 115, -14], atol=1e-8)
                    np.testing.assert_allclose(world['orientation'], np.diag([-1, 1, -1]), atol=1e-8)
                    for key in ('joints_mm', 'vertices_mm'):
                        np.testing.assert_allclose(world[key], np.array(fit[key]) @ rotation.T + transform[:3, 3])
                    np.testing.assert_allclose(g.frame(tilt=angle)['methods']['classical']['workspace']['palm_mm'],
                                               [0., 0., 0.], atol=1e-8)
                    packet = playground_pose(result, {'faces': np.array([[0, 1, 2]])})
                    self.assertEqual(packet['frame'], 'calibrated_workspace')
                    np.testing.assert_allclose(packet['vertices_mm'], world['vertices_mm'])
                stale = g.frame(motion=False)
                self.assertNotIn('T_workspace_from_camera_mm', stale)
                self.assertNotIn('workspace', stale['methods']['classical'])
                self.assertEqual(playground_pose(stale, {}), {'status': 'no_pitch'})
                g.cal.reset_stream()
                self.assertEqual(g.frame()['workspace_calibration']['stage'], 'idle')

    def test_origin_is_the_target_and_measured_stroke_and_normal_set_the_axes(self):
        g = Gesture()
        offset = 14 * g.right
        while g.cal.stage == 'center':
            g.frame(offset)
        g.frame(offset, palm_angle=14)
        for i in range(30):
            # The palm stays fixed while the phone pitches slightly during integration.
            g.frame(offset, tilt=1.3 * np.sin(i), palm_angle=14)
        self.assertEqual(g.cal.stage, 'forward')
        stroke = Rotation.from_rotvec(g.g * np.deg2rad(12)).apply(g.forward)
        for d in range(0, 151, 5):
            g.frame(offset + d * stroke)
        for _ in range(7):
            g.frame(offset + 150 * stroke + 80 * g.right)
        self.assertEqual(g.cal.stage, 'ready')
        transform = np.asarray(g.frame()['T_workspace_from_camera_mm'])
        r = transform[:3, :3]
        np.testing.assert_allclose(r @ g.target + transform[:3, 3], 0, atol=1e-9)
        np.testing.assert_allclose(r @ stroke, [0, 1, 0], atol=1e-9)
        down = Rotation.from_rotvec(g.forward * np.deg2rad(14)).apply(g.g)
        perpendicular = down - stroke * (down @ stroke)
        np.testing.assert_allclose(r @ (perpendicular / np.linalg.norm(perpendicular)), [0, 0, -1], atol=1e-9)

    def test_depth_color_size_and_closed_circle(self):
        g = Gesture()
        ray = (g.target - g.mid) / 750
        blank = np.zeros((480, 640, 3), np.uint8)
        radii = []
        for d, channel in ((-250, 2), (0, 1), (350, 0)):
            status = g.frame(d * ray)['workspace_calibration']
            image = cv2.imdecode(np.frombuffer(calibration_image(blank, status), np.uint8), cv2.IMREAD_COLOR)
            chosen = image[:, :, channel].astype(float)
            other = np.delete(image, channel, axis=2).max(axis=2)
            y, x = np.nonzero(chosen > other + 45.)
            h, w = image.shape[:2]
            np.testing.assert_allclose([x.mean(), y.mean()], [(w - 1) / 2, (h - 1) / 2], atol=1.5)
            dx, dy = x - (w - 1) / 2, y - (h - 1) / 2
            radius = np.median(np.hypot(dx, dy))
            radii.append(radius)
            angles = np.degrees(np.arctan2(dy, dx))
            if d == 0:
                self.assertTrue(np.any(np.abs(angles) < 3))
            else:
                self.assertFalse(np.any(np.abs(angles) < 8))
        self.assertGreater(radii[0], radii[1])
        self.assertGreater(radii[1], radii[2])

    def test_stability_flatness_and_fresh_stereo_gate_the_hold(self):
        g = Gesture()
        for _ in range(32):
            g.frame(140 * g.right)
        self.assertEqual(g.cal.stage, 'center')
        for kwargs in (dict(motion=False), dict(support=False)):
            for _ in range(32):
                g.frame(**kwargs)
            self.assertEqual(g.cal.stage, 'center')
        for kwargs in (dict(palm_angle=60), dict(curled=True)):
            for _ in range(40):
                g.frame(**kwargs)
            self.assertEqual(g.cal.stage, 'palm')
        for i in range(40):
            g.frame(((-1)**i * 16) * g.right)
        self.assertEqual(g.cal.stage, 'palm')
        g.hold()
        g.straight(48)
        for _ in range(7):
            result = g.frame(44 * g.forward + 80 * g.right)
        self.assertEqual(g.cal.stage, 'center')
        self.assertIn('short', result['workspace_calibration']['retry_reason'])
        self.assertNotIn('T_workspace_from_camera_mm', result)

    def test_reversal_and_tracking_loss(self):
        g = Gesture()
        g.hold()
        g.straight()
        for d in range(150, 65, -5):
            g.frame(d * g.forward)
        self.assertEqual(g.cal.stage, 'ready')
        g.cal.start()
        g.hold()
        g.straight()
        for _ in range(10):
            result = g.frame(support=False)
        self.assertEqual(g.cal.stage, 'center')
        self.assertNotIn('T_workspace_from_camera_mm', result)

    def test_preview_controls_use_the_trackers_state_and_exact_image(self):
        g = Gesture()
        g.cal.reset_stream()
        with Preview(0, g.cal) as preview:
            base = 'http://127.0.0.1:' + str(preview.server.server_port)
            with urlopen(base + '/calibrate') as page:
                self.assertIn(b'Red means too close', page.read())
            with urlopen(Request(base + '/calibration/start', method='POST')) as started:
                self.assertEqual(json.load(started)['stage'], 'center')
            result = g.frame()
            preview.update(result, json.dumps(result), np.zeros((480, 640, 3), np.uint8), None)
            with urlopen(base + '/calibration/frame.jpg') as frame:
                self.assertEqual(json.loads(frame.headers['X-Calibration']), result['workspace_calibration'])
                self.assertEqual(frame.read(2), b'\xff\xd8')
            with urlopen(base + '/pose.json') as pose:
                self.assertEqual(json.load(pose), result)
