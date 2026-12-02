import json
import unittest
from urllib.request import Request, urlopen

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from track_preview import Preview, arm_target, playground_pose
from workspace_calibration import WorkspaceCalibration, held_pose


class Gesture:
    """Known stereo rig and right hand, with independent 3D motion about the baseline midpoint."""
    def __init__(self, wide=0, roll=0., legacy=False, pitch=18.):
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
        elevation = np.deg2rad(pitch)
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
        sequence = round(self.pts * 20)
        result = dict(wide_index=self.wide, placement_method='classical', methods={'classical': fit},
                      sequence=sequence, pts=[[sequence, 20], [sequence, 20]])
        self.cal.update(meta, result, None, self.pts)
        return result

    def hold(self):
        for _ in range(45):
            self.frame()
        assert self.cal.stage == 'center'
        self.cal.capture('center')

    def straight(self, distance=150):
        for d in range(0, distance + 1, 6):
            self.frame(d * self.forward, tilt=d / 25)
        assert self.cal.stage == 'forward'


class WorkspaceTests(unittest.TestCase):
    def test_reversed_palm_normal_preserves_up_and_right(self):
        g = Gesture(roll=65., pitch=-12.)
        g.frame(palm_angle=180.)
        g.cal.capture('center')
        g.frame(100 * g.forward)
        g.cal.capture('forward')
        result = g.frame(20 * g.right + 100 * g.forward - 30 * g.g)
        pose = result['methods']['classical']['workspace']
        np.testing.assert_allclose(pose['palm_mm'], [20, 100, 30], atol=1e-8)
        self.assertAlmostEqual(np.linalg.det(pose['orientation']), 1.)
        for degrees in (-115., 40., 180.):
            turned = g.frame(palm_angle=degrees)['methods']['classical']['workspace']
            expected = Rotation.from_euler('y', degrees, degrees=True).as_matrix() @ np.diag([-1, 1, -1])
            np.testing.assert_allclose(turned['orientation'], expected, atol=1e-8)

    def test_signed_stroke_rise_sets_pitch_with_identical_phone_and_flat_palm(self):
        # Only the direction of travel changes across these gestures. Both the
        # phone and palm report level, including for a stroke outside the old elevation gate.
        hand = {'faces': [[0, 1, 2]]}
        for degrees in (-42., 0., 42.):
            with self.subTest(degrees=degrees):
                g = Gesture(pitch=0.)
                g.hold()
                angle = np.deg2rad(degrees)
                forward = np.array([0., -np.sin(angle), -np.cos(angle)])
                up = np.array([0., -np.cos(angle), np.sin(angle)])
                for d in range(0, 151, 5):
                    result = g.frame(d * forward)
                self.assertEqual(g.cal.stage, 'forward')
                g.cal.capture('forward')
                for tilt in (0., 10., -7.):
                    result = g.frame(150 * forward + 25 * up, tilt=tilt)
                    status = result['workspace_calibration']
                    self.assertEqual(status['pitch_deg'], degrees + tilt)
                    self.assertEqual(status['phone_pitch_deg'], tilt)
                    for position in (playground_pose(result, hand)['palm_mm'], arm_target(result, 0.)['position']):
                        np.testing.assert_allclose(position, [0, 150, 25], atol=1e-8)

    def test_level_feedback_before_a_stroke_with_pitch_roll_and_offset_heading(self):
        for pitch, roll in ((18., 0.), (-32., 90.), (90., 0.)):
            g = Gesture(pitch=pitch, roll=roll)
            g.hold()
            a = g.frame()
            b = g.frame(150 * g.forward, tilt=-5.)
            h = {'faces': [[0, 1, 2]], 'joints': np.array(b['methods']['classical']['joints_mm']) * .001}
            h['vertices'] = h['joints'][5:8]
            for getter, field in ((lambda r: playground_pose(r, h), 'palm_mm'),
                                  (lambda r: arm_target(r, 0.), 'position')):
                first, last = getter(a), getter(b)
                self.assertEqual(last['frame'], 'gravity_aligned')
                travel = np.subtract(last[field], first[field])
                self.assertAlmostEqual(np.linalg.norm(travel), 150.)
                self.assertAlmostEqual(travel[2], 0.)
            held = held_pose(b, b['methods']['classical'])
            c = g.frame(tilt=8.)
            del c['placement_method']
            c['held_stereo_pose'] = held
            np.testing.assert_allclose(playground_pose(c, h)['palm_mm'], playground_pose(b, h)['palm_mm'])
            stale = g.frame(motion=False)
            self.assertEqual(playground_pose(stale, h)['status'], 'no_pitch')
            self.assertEqual(arm_target(stale, 0.)['status'], 'no_pitch')

    def test_stroke_parallel_to_palm_normal_cannot_define_a_frame(self):
        g = Gesture()
        g.hold()
        for d in range(0, 151, 5):
            result = g.frame(d * g.g)
        self.assertNotIn('T_stroke_from_camera_mm', result)
        for _ in range(15):
            result = g.frame(150 * g.g)
        self.assertEqual(g.cal.stage, 'forward')
        with self.assertRaises(ValueError):
            g.cal.capture('forward')
        self.assertNotIn('T_workspace_from_camera_mm', result)

    def test_both_eye_orders_and_signed_axes_with_pitch_during_and_after_stroke(self):
        for wide, roll, legacy in ((0, 0, True), (1, 165., False), (0, 90., False)):
            with self.subTest(wide=wide, roll=roll, legacy=legacy):
                g = Gesture(wide, roll, legacy)
                status = g.frame()['workspace_calibration']
                g.hold()
                g.straight()
                g.frame(150 * g.forward + 100 * g.right)  # an isolated bad depth/position
                for _ in range(6):
                    g.frame(150 * g.forward)
                self.assertEqual(g.cal.stage, 'forward')
                g.cal.capture('forward')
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
                    np.testing.assert_allclose(packet['palm_mm'], world['palm_mm'])
                    np.testing.assert_allclose(packet['vertices_mm'], world['vertices_mm'])
                stale = g.frame(motion=False)
                self.assertNotIn('T_workspace_from_camera_mm', stale)
                self.assertNotIn('workspace', stale['methods']['classical'])
                self.assertEqual(playground_pose(stale, {}), {'status': 'no_pitch'})
                g.cal.reset_stream()
                self.assertEqual(g.frame()['workspace_calibration']['stage'], 'idle')

    def test_origin_is_the_held_palm_and_measured_stroke_and_normal_set_the_axes(self):
        g = Gesture()
        offset = 65 * g.right + 50 * (g.target - g.mid) / 750
        g.frame(offset, palm_angle=14)
        g.cal.capture('center')
        stroke = Rotation.from_rotvec(g.g * np.deg2rad(12)).apply(g.forward)
        for d in range(0, 151, 5):
            g.frame(offset + d * stroke)
        g.cal.capture('forward')
        self.assertEqual(g.cal.stage, 'ready')
        transform = np.asarray(g.frame()['T_workspace_from_camera_mm'])
        r = transform[:3, :3]
        np.testing.assert_allclose(r @ (g.target + offset) + transform[:3, 3], 0, atol=1e-9)
        np.testing.assert_allclose(r @ stroke, [0, 1, 0], atol=1e-9)
        down = Rotation.from_rotvec(g.forward * np.deg2rad(14)).apply(g.g)
        perpendicular = down - stroke * (down @ stroke)
        np.testing.assert_allclose(r @ (perpendicular / np.linalg.norm(perpendicular)), [0, 0, -1], atol=1e-9)

    def test_capture_at_any_depth_and_below_previous_travel_limit(self):
        for depth in (250, 1800):
            g = Gesture()
            origin = (depth - 750) * (g.target - g.mid) / 750
            g.frame(origin, support=False)
            self.assertEqual(g.cal.capture('center')['stage'], 'forward')
            g.frame(origin + g.forward, support=False)
            self.assertEqual(g.cal.capture('forward')['stage'], 'ready')

    def test_captures_require_a_current_pose_and_distinct_positions(self):
        g = Gesture()
        for kwargs in (dict(motion=False),):
            g.frame(**kwargs)
            with self.assertRaises(ValueError):
                g.cal.capture('center')
        g.hold()
        g.frame()
        with self.assertRaises(ValueError):
            g.cal.capture('forward')
        self.assertEqual(g.cal.stage, 'forward')

    def test_cancel_restores_previous_frame_only_for_the_same_stream(self):
        g = Gesture()
        self.assertEqual(g.cal.cancel()['stage'], 'idle')
        g.cal.start()
        g.hold()
        g.straight()
        for _ in range(15):
            original = g.frame(150 * g.forward, tilt=8)
        g.cal.capture('forward')
        original = g.frame(150 * g.forward, tilt=8)
        expected = original['T_workspace_from_camera_mm']
        g.cal.start()
        g.hold()
        g.cal.start()
        self.assertEqual(g.cal.cancel()['stage'], 'ready')
        np.testing.assert_allclose(g.frame(tilt=8)['T_workspace_from_camera_mm'], expected)
        self.assertEqual(g.cal.cancel()['stage'], 'ready')
        g.cal.start()
        g.cal.reset_stream()
        self.assertEqual(g.cal.cancel()['stage'], 'idle')
        self.assertNotIn('T_workspace_from_camera_mm', g.frame())

    def test_preview_controls_use_the_trackers_state_and_exact_image(self):
        g = Gesture()
        g.cal.reset_stream()
        with Preview(0, g.cal) as preview:
            base = 'http://127.0.0.1:' + str(preview.server.server_port)
            for route in ('/', '/playground', '/calibrate'):
                with urlopen(base + route) as page:
                    self.assertIn(b'aria-keyshortcuts="c"', page.read())
            with urlopen(Request(base + '/calibration/start', method='POST')) as started:
                self.assertEqual(json.load(started)['stage'], 'center')
            result = g.frame()
            result['host_timing_ms'] = dict(phone_clock_half_rtt=2.5, capture=10., track_end=55.)
            result['methods']['classical']['diagnostics'] = dict(mean_surface_error_mm=3.25)
            preview.update(result, json.dumps(result), np.zeros((480, 640, 3), np.uint8), None,
                           None, {}, g.k, None)
            with urlopen(base + '/camera.jpg') as frame:
                diagnostics = json.loads(frame.headers['X-Tracking'])
                self.assertEqual(diagnostics['sequence'], result['sequence'])
                self.assertEqual((diagnostics['mean_error_mm'], diagnostics['usb_rtt_ms'],
                                  diagnostics['capture_to_pose_ms']), (3.25, 5., 45.))
                self.assertEqual(diagnostics['palm_depth_mm'], result['methods']['classical']['palm_mm'][2])
                self.assertEqual(json.loads(frame.headers['X-Calibration']), result['workspace_calibration'])
                self.assertEqual(frame.read(2), b'\xff\xd8')
            with urlopen(base + '/calibration/frame.jpg') as frame:
                self.assertEqual(json.loads(frame.headers['X-Calibration']), result['workspace_calibration'])
                self.assertEqual(frame.read(2), b'\xff\xd8')
            with urlopen(base + '/pose.json') as pose:
                self.assertEqual(json.load(pose), result)
            with urlopen(Request(base + '/calibration/cancel', method='POST')) as canceled:
                self.assertEqual(json.load(canceled)['stage'], 'idle')
            with urlopen(base + '/camera.jpg') as frame:
                self.assertEqual(frame.status, 204)
                self.assertEqual(json.loads(frame.headers['X-Calibration'])['stage'], 'idle')
