"""Capture-timed One Euro filtering for the selected hand's rigid and articulated pose."""
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation

from track_geometry import PALM_JOINTS, palm_axes
from workspace_calibration import transform_fit


# Express translation in units of 10 cm so its speed has a comparable scale
# to joint rotation in radians. Both use the same cutoff and speed response.
POSITION_UNIT_M = .10
PARAMETERS = {'min_cutoff': (5., .1, 30.), 'beta': (15., 0., 60.)}

# OpenPose joint indices in the MANO skinning matrix's bone order.
BONE_JOINTS = np.array([0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3])
TIP_JOINTS = [8, 12, 20, 16, 4]
TIP_BONES = [3, 6, 9, 12, 15]


class FilterSettings:
    def __init__(self):
        self.lock = Lock()
        self.values = dict(enabled=True, **{k: bounds[0] for k, bounds in PARAMETERS.items()})
        self.generation = 0

    def snapshot(self):
        with self.lock:
            return self.values.copy(), self.generation

    def update(self, patch):
        if not isinstance(patch, dict):
            raise ValueError('Expected a settings object')
        for key, value in patch.items():
            if key == 'enabled' and isinstance(value, bool):
                continue
            if (key not in PARAMETERS or type(value) not in (int, float)
                    or not PARAMETERS[key][1] <= value <= PARAMETERS[key][2]):
                raise ValueError(f'Invalid filter setting: {key}')
        with self.lock:
            if patch.get('enabled', self.values['enabled']) != self.values['enabled']:
                self.generation += 1
            self.values.update(patch)
            return self.values.copy()


class OneEuro:
    """A vector, or a batch of independent rotations expressed in their parent frames."""
    def __init__(self):
        self.time = None

    def update(self, sample, t, cutoff, beta, trust=1.):
        dt = t - self.time if self.time is not None else 0.
        self.time = t
        rotation = isinstance(sample, Rotation)
        if not 0. < dt < .5:
            self.value = sample
            self.velocity = np.zeros_like(sample.as_rotvec() if rotation else sample)
            return sample
        # Spatial rotation error and its velocity share the fixed parent coordinate axes.
        delta = (sample * self.value.inv()).as_rotvec() if rotation else sample - self.value
        rate = 2. * np.pi * dt
        derivative_rate = 2. * rate  # Fixed 2 Hz derivative cutoff.
        self.velocity += derivative_rate / (1. + derivative_rate) * (delta / dt - self.velocity)
        # Confidence reduces bandwidth. Scaling the correction itself would
        # cap the fraction of motion followed on every frame, even at high speed.
        gain = rate * trust * (cutoff + beta * np.linalg.norm(self.velocity, axis=-1, keepdims=True))
        step = gain / (1. + gain) * delta
        self.value = Rotation.from_rotvec(step) * self.value if rotation else self.value + step
        return self.value


def repose(hand, model, local, filtered, root):
    """Apply parent-local rotations down each finger, then skin the observed mesh by the joint corrections."""
    parents = model.bone_parents
    measured = np.empty((16, 3, 3))
    target = np.empty_like(measured)
    measured[0] = target[0] = root
    pivots = hand['joints'][BONE_JOINTS]
    new_pivots = pivots.copy()
    correction = np.empty_like(measured)
    correction[0] = np.eye(3)
    for k in range(1, 16):
        parent = parents[k]
        measured[k] = measured[parent] @ local[k - 1]
        target[k] = target[parent] @ filtered[k - 1]
        correction[k] = target[k] @ measured[k].T
        new_pivots[k] = new_pivots[parent] + correction[parent] @ (pivots[k] - pivots[parent])
    shift = new_pivots - (correction @ pivots[..., None])[..., 0]
    joints = hand['joints'].copy()
    joints[BONE_JOINTS] = new_pivots
    joints[TIP_JOINTS] = (correction[TIP_BONES] @ joints[TIP_JOINTS, :, None])[..., 0] + shift[TIP_BONES]
    weights = model.skin_weights
    blended = (weights @ correction.reshape(16, 9)).reshape(-1, 3, 3)
    vertices = (blended @ hand['vertices'][..., None])[..., 0] + weights @ shift
    return {**hand, 'joints': joints, 'vertices': vertices}


class HandPoseFilter:
    def __init__(self):
        self.settings = FilterSettings()
        self.generation = 0
        self.reset()

    def reset(self):
        self.palm, self.wrist, self.fingers = OneEuro(), OneEuro(), OneEuro()
        self.held = None

    def apply(self, result, hand, model, t, include_mesh):
        settings, generation = self.settings.snapshot()
        if generation != self.generation or hand is None:
            self.reset()
            self.generation = generation
        enabled = settings['enabled']
        result['one_euro_enabled'] = enabled
        method = result.get('placement_method')
        fit = result['methods'].get(method)
        if not enabled:
            if fit is not None:
                result['pose_estimate'] = {k: fit[k] for k in ('valid', 'palm_mm', 'orientation', 'model_rotation',
                                           'confidence', 'joints_mm', 'vertices_mm', 'workspace') if k in fit}
            return hand
        if hand is None:
            return None

        if 'finger_rotations' in hand:
            local, root = hand['finger_rotations'], hand['root_rotation']
        else:
            # FAH exposes the skinned MANO surface. Recover its bone frames with FAH's own fitter.
            frames, _ = model.parts.rotations(hand['vertices'])
            local = frames[model.bone_parents[1:]].transpose(0, 2, 1) @ frames[1:]
            root = frames[0]
        angles = Rotation.from_matrix(local)
        fresh = self.fingers.time is None or not 0. < t - self.fingers.time < .5
        filtered = self.fingers.update(angles, t, settings['min_cutoff'], settings['beta'])
        if not fresh:
            hand = repose(hand, model, angles.as_matrix(), filtered.as_matrix(), root)
        if fit is None:
            if self.held is not None and 'held_stereo_pose' in result:
                result['held_pose_estimate'] = self.held
            return hand

        def trust(channel):
            level = fit['confidence'].get(channel, fit['confidence']['position'])
            return {'supported': 1., 'model_dependent': .8, 'weak': .55}[level]

        palm = self.palm.update(np.asarray(fit['palm_mm']) / 1000., t,
                                settings['min_cutoff'], settings['beta'] / POSITION_UNIT_M, trust('position')) * 1000.
        axes = self.wrist.update(Rotation.from_matrix(fit['orientation']), t,
                                 settings['min_cutoff'], settings['beta'], trust('orientation')).as_matrix()
        correction = axes @ palm_axes(hand['joints']).T
        center = hand['joints'][PALM_JOINTS].mean(axis=0)
        def place(points):
            return ((points - center) @ correction.T * 1000. + palm).tolist()
        pose = dict(valid=True, palm_mm=palm.tolist(), orientation=axes.tolist(), model_rotation=correction.tolist(),
                    confidence=fit['confidence'], joints_mm=place(hand['joints']))
        if include_mesh:
            pose['vertices_mm'] = place(hand['vertices'])
        self.held = dict(palm_mm=pose['palm_mm'], orientation=pose['orientation'], sequence=result['sequence'])
        if 'T_workspace_from_camera_mm' in result:
            pose['workspace'] = transform_fit(pose, np.asarray(result['T_workspace_from_camera_mm']))
            self.held['workspace'] = {k: pose['workspace'][k] for k in ('palm_mm', 'orientation')}
        result['pose_estimate'] = pose
        return hand
