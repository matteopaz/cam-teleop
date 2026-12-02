import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from track import Tracker, WIDE, crop_key, current_frame_pipeline


class FilterIntegrationTest(unittest.TestCase):
    def test_speculative_work_uses_current_pixels_and_current_verified_crop(self):
        keys = {1: (103, 127, 300), 2: (104, 126, 301), 3: (210, 90, 340), 4: None}
        tracker = Mock()
        tracker.prepare.side_effect = lambda meta, planes, **kwargs: SimpleNamespace(
            images=[meta], start=0., result={'wide_index': 0, 'timing_ms': {}})
        tracker.hand.detect_right.side_effect = lambda image: (keys[image], None, .9) if keys[image] else None
        tracker.hand.regressor.side_effect = lambda image, key, full=False: (image, key)
        tracker.observe.side_effect = lambda frame, articulation: (frame.images[0], articulation)
        def match(frame):
            return frame.images[0]
        tracker.match_detection.side_effect = match
        results = []
        def publish(observation, field):
            results.append((*observation, field.result() if field else None))
        frames = [(1, ()), (2, ()), (3, ()), (4, ()), (None, ()), (2, ())]
        reset = Mock()
        with patch('hand_model.requires_full_hand', side_effect=lambda image, _: image == 3), \
             ThreadPoolExecutor(1) as pool, ThreadPoolExecutor(1) as stereo:
            current_frame_pipeline(tracker, frames, pool, stereo, publish, reset, None)
        expected = []
        for i in (1, 2, 3, 4, 2):
            fit = (i, crop_key(keys[i])) if keys[i] else None
            if i == 3:
                fit = (i, keys[i])
            expected.append((i, fit, i if fit else None))
        self.assertEqual(results, expected)
        reset.assert_called_once()

    def test_both_solvers_and_preview_receive_filtered_observations(self):
        image = np.zeros((16, 32, 3), dtype=np.uint8)
        raw = np.full(image.shape[:2], 10., dtype=np.float32)
        clean = raw.copy()
        clean[:, :4] = np.nan
        view = {'pts': [1, 60], 'width':32, 'height':16, 'K':np.eye(3).tolist()}
        meta = {'model':'test', 'sequence':1, 'cameras':[WIDE, 'other'], 'views':[view, view],
                'T_1_from_0_mm':np.eye(3,4).tolist()}
        crop = SimpleNamespace(rig=SimpleNamespace(scale=1.), left=image, right=image, max_disp=16, origin=(0,0), mask=np.ones(raw.shape, bool))
        with patch('track.HandModel') as model, patch('track.StereoMatcher') as matcher, \
             patch('track.Rectification') as rig, patch('track.rgb_views', return_value=[image,image]), \
             patch('track.filter_hand_disparity',return_value=(clean,{'rejected':64})) as quality, \
             patch('track.fit_pose',side_effect=lambda *a, **kw: {'valid':False,'reason':'test'}) as fit:
            model.return_value.estimate.return_value = {'score':1.}
            matcher.side_effect = [Mock(compute=Mock(return_value=raw)) for _ in range(2)]
            rig.return_value.prepare.return_value = crop
            tracker = Tracker('auto',['classical','neural'], stereo_hand_pixels=0)
            tracker.pose_filter.settings.update({'enabled': False})  # This fixture supplies disparity only.
            result, display = tracker.process(meta,None,preview=True)
        model.return_value.estimate.assert_called_once()
        self.assertEqual(quality.call_count,2)
        for idx,name in enumerate(('classical','neural')):
            self.assertIs(fit.call_args_list[idx].args[1],clean)
            self.assertIs(display[3][name],clean)
            self.assertEqual(result['methods'][name]['disparity_quality']['rejected'],64)

    def test_hold_only_the_current_hand_across_empty_clouds(self):
        image = np.zeros((16, 32, 3), dtype=np.uint8)
        view = {'width': 32, 'height': 16, 'K': np.eye(3).tolist()}
        meta = {'model': 'test', 'cameras': [WIDE, 'other'], 'views': [view, view],
                'T_1_from_0_mm': np.eye(3, 4).tolist()}
        crop = SimpleNamespace(rig=SimpleNamespace(scale=1.), left=image, right=image, max_disp=16, origin=(0, 0), mask=np.ones(image.shape[:2], bool))
        measured = {'valid': True, 'confidence': {'position': 'weak'},
                    'palm_mm': [10., -5., 450.], 'orientation': np.eye(3).tolist()}
        missing = {'valid': False, 'reason': 'no_stereo_points'}
        with patch('track.HandModel') as model, patch('track.StereoMatcher'), \
             patch('track.Rectification') as rig, patch('track.rgb_views', return_value=[image, image]), \
             patch('track.filter_hand_disparity', return_value=(image[:, :, 0], {})), \
             patch('track.fit_pose', side_effect=[measured, missing, missing, missing]):
            model.return_value.estimate.side_effect = [{'score': .9}] * 3 + [None, {'score': .9}]
            rig.return_value.prepare.return_value = crop
            tracker = Tracker('auto', ['classical'], stereo_hand_pixels=0)
            tracker.pose_filter.settings.update({'enabled': False})  # Exercise the raw placement history.
            results = []
            for sequence in range(5):
                view['pts'] = [sequence, 30]
                results.append(tracker.process({**meta, 'sequence': sequence}, None)[0])
        self.assertEqual(results[0]['placement_method'], 'classical')
        for i in (1, 2):
            self.assertEqual(results[i]['held_stereo_pose']['sequence'], 0)
            self.assertFalse(results[i]['methods']['classical']['valid'])
        for i in (3, 4):
            self.assertNotIn('held_stereo_pose', results[i])
