import json
import struct
import unittest

import numpy as np

from track_geometry import palm_axes
from track_preview import mesh_frame, playground_pose


class PlaygroundPoseTests(unittest.TestCase):
    def test_preview_uses_valid_registration_without_requiring_mesh_logging(self):
        hand = {'vertices': np.array([[.01, 0., .4], [0., .02, .4], [0., 0., .41]]),
                'joints': np.tile([0., 0., .4], (21, 1)), 'faces': np.array([[0, 1, 2]])}
        hand['joints'][5, 0], hand['joints'][17, 0] = .02, -.02
        hand['joints'][0, 1], hand['joints'][9, 1] = -.03, .03
        fit = {'valid': True, 'confidence': {'position': 'supported'}, 'palm_mm': [15., 20., 380.],
               'model_rotation': [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]}
        result = {'sequence': 7, 'placement_method': 'neural', 'methods': {'classical': {'valid': False}, 'neural': fit}}
        pose = playground_pose(result, hand)
        self.assertEqual(pose['method'], 'neural')
        self.assertEqual(pose['triangles'], [0, 1, 2])
        np.testing.assert_allclose(pose['vertices_mm'], [[15, 30, 380], [-5, 20, 380], [15, 20, 390]])
        last_faces = None
        for send_topology in (True, False):
            wire, last_faces = mesh_frame(result, hand, 5., False, last_faces)
            size, header_size, float_count = struct.unpack_from('<III', wire)
            self.assertEqual(size, len(wire) - 4)
            self.assertEqual(json.loads(wire[12:12 + header_size])['sequence'], 7)
            offset = 12 + header_size
            vertices = np.frombuffer(wire, '<f4', count=float_count, offset=offset)
            np.testing.assert_allclose(vertices.reshape(-1, 3), pose['vertices_mm'])
            faces = np.frombuffer(wire, '<u4', offset=offset + 4 * float_count)
            self.assertEqual(faces.tolist(), pose['triangles'] if send_topology else [])
        self.assertNotIn('vertices_mm', fit)
        fit['valid'] = False
        del result['placement_method']
        self.assertEqual(playground_pose(result, hand)['placement'], 'unlocated')
        result['held_stereo_pose'] = {'palm_mm': fit['palm_mm'], 'orientation':
            (np.asarray(fit['model_rotation']) @ palm_axes(hand['joints'])).tolist(), 'sequence': 7}
        hand['vertices'][2, 2] += .015
        held = playground_pose(result, hand)
        self.assertEqual(held['placement'], 'held')
        np.testing.assert_allclose(held['vertices_mm'], [[15, 30, 380], [-5, 20, 380], [15, 20, 405]])
        self.assertEqual(playground_pose(result, None), {'status': 'no_right_hand'})
        self.assertEqual(playground_pose(None, None), {'status': 'waiting'})
