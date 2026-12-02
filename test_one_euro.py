import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from one_euro import BONE_JOINTS, HandPoseFilter, OneEuro
from test_track_geometry import example_hand
from track_geometry import palm_axes


class OneEuroTests(unittest.TestCase):
    def test_capture_time_gain_and_angular_shortest_path(self):
        f = OneEuro()
        f.update(np.zeros(3), 0., 1., 0.)
        value = f.update(np.ones(3), .1, 1., 0.)
        np.testing.assert_allclose(value, 2*np.pi*.1 / (1 + 2*np.pi*.1))
        np.testing.assert_array_equal(f.update(np.ones(3), .8, 1., 0.), np.ones(3))
        a, b = Rotation.from_euler('z', [[179.], [-179.]], degrees=True)
        r = OneEuro()
        r.update(a, 0., 2., 0.)
        midway = r.update(b, .03, 2., 0.)
        self.assertTrue(0 < (midway * a.inv()).as_rotvec()[2] < np.deg2rad(2))

    def test_weak_palm_follows_the_first_moving_frame_with_shared_tuning(self):
        f = HandPoseFilter()
        joints, vertices, faces = example_hand()
        hand = dict(joints=joints/1000, vertices=vertices/1000, faces=faces,
                    finger_rotations=np.repeat(np.eye(3)[None], 15, axis=0), root_rotation=np.eye(3))
        model = SimpleNamespace(bone_parents=[-1,0,1,2,0,4,5,0,7,8,0,10,11,0,13,14],
                                skin_weights=np.eye(16)[np.zeros(len(vertices), dtype=int)])
        settings, _ = f.settings.snapshot()
        self.assertEqual(set(settings), {'enabled', 'min_cutoff', 'beta'})
        axis = palm_axes(joints)
        for seq, x in enumerate((0., 0., 1000. * .4 / 30)):
            fit = dict(palm_mm=[x, 0., 400.], orientation=axis.tolist(), confidence={'position': 'weak'})
            result = dict(sequence=seq, placement_method='classical', methods={'classical': fit})
            f.apply(result, hand, model, seq / 30, False)
        self.assertGreater(result['pose_estimate']['palm_mm'][0], x * .65)
        self.assertLess(result['pose_estimate']['palm_mm'][0], x)

    def test_each_joint_opens_its_own_cutoff(self):
        fast = OneEuro()
        base = Rotation.identity(2)
        fast.update(base, 0., 1., 2.)
        sample = Rotation.from_rotvec([[0., 0., .01], [0., 0., 1.]])
        result = fast.update(sample, .02, 1., 2.).magnitude() / sample.magnitude()
        self.assertGreater(result[1], result[0])

    def test_pose_mesh_hold_raw_switch_and_reacquisition(self):
        f = HandPoseFilter()
        joints, verts, faces = example_hand()
        weights = np.zeros((len(verts), 16))
        weights[:, 0] = 1.
        model = SimpleNamespace(bone_parents=[-1,0,1,2,0,4,5,0,7,8,0,10,11,0,13,14], skin_weights=weights)
        angles = np.repeat(np.eye(3)[None], 15, axis=0)
        hand = dict(joints=joints/1000, vertices=verts/1000, faces=faces,
                    finger_rotations=angles, root_rotation=np.eye(3))
        axes = palm_axes(joints)
        def result(x, seq):
            fit = dict(palm_mm=[x, 0, 400], orientation=axes.tolist(), confidence={'position': 'supported'})
            return dict(sequence=seq, placement_method='classical', methods={'classical': fit})
        first = result(0., 1)
        f.apply(first, hand, model, 0., True)
        # Bend the index's proximal joint. The next joint and fingertip rotate around it.
        changed = {**hand, 'finger_rotations': angles.copy(), 'joints': hand['joints'].copy()}
        bend = Rotation.from_euler('x', 60, degrees=True).as_matrix()
        changed['finger_rotations'][0] = bend
        pivot = hand['joints'][5]
        changed['joints'][6:9] = (hand['joints'][6:9] - pivot) @ bend.T + pivot
        second = result(12., 2)
        shown = f.apply(second, changed, model, .025, True)
        estimate = second['pose_estimate']
        self.assertTrue(0 < estimate['palm_mm'][0] < 12.)
        self.assertEqual(second['methods']['classical']['palm_mm'][0], 12.)
        np.testing.assert_allclose(np.linalg.norm(np.diff(shown['joints'][5:9], axis=0), axis=1),
                                   np.linalg.norm(np.diff(hand['joints'][5:9], axis=0), axis=1))
        self.assertGreater(np.linalg.norm(shown['joints'][8] - changed['joints'][8]), .001)
        np.testing.assert_allclose(shown['joints'][BONE_JOINTS[4:]], changed['joints'][BONE_JOINTS[4:]])
        held = dict(methods={}, held_stereo_pose=second['methods']['classical'])
        f.apply(held, changed, model, .05, False)
        self.assertEqual(held['held_pose_estimate']['palm_mm'], estimate['palm_mm'])
        self.assertNotIn('pose_estimate', held)
        f.apply({'methods': {}}, None, model, .06, False)
        again = result(80., 4)
        f.apply(again, hand, model, .07, False)
        np.testing.assert_allclose(again['pose_estimate']['palm_mm'], [80., 0., 400.])
        f.settings.update({'enabled': False})
        raw = result(92., 5)
        self.assertIs(f.apply(raw, changed, model, .09, False), changed)
        self.assertEqual(raw['pose_estimate']['palm_mm'][0], 92.)
