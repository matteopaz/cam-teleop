"""Capture-timed One Euro filtering for the selected hand's rigid and articulated pose."""
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation

from track_geometry import PALM_JOINTS, palm_axes
from workspace_calibration import held_pose, transform_fit


# Express translation in units of 10 cm so its speed has a comparable scale
# to joint rotation in radians. Both use the same cutoff and speed response.
POSITION_UNIT_M = .10
PARAMETERS = {'min_cutoff': (.5, .01, 240.), 'beta': (2.3, 0., 600.)}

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
            self.speed = np.zeros_like(self.velocity[..., :1])
            return sample
        # Spatial rotation error and its velocity share the fixed parent coordinate axes.
        delta = (sample * self.value.inv()).as_rotvec() if rotation else sample - self.value
        rate = 2. * np.pi * dt
        derivative_rate = 2. * rate  # Fixed 2 Hz derivative cutoff.
        derivative_alpha = derivative_rate / (1. + derivative_rate)
        velocity = delta / dt
        speed = np.linalg.norm(velocity, axis=-1, keepdims=True)
        self.speed += derivative_alpha * (speed - self.speed)
        # Compare the previous motion direction with this innovation. A first
        # spike or a reversal does not earn the faster coherent-motion response.
        dot = np.sum(self.velocity * velocity, axis=-1, keepdims=True)
        denom = self.speed * speed
        coherence = np.clip(np.divide(dot, denom, out=np.zeros_like(denom), where=denom > 0.), 0., 1.)
        self.velocity += derivative_alpha * (velocity - self.velocity)
        directed_speed = np.linalg.norm(self.velocity, axis=-1, keepdims=True)
        base = rate * trust * cutoff
        adaptive = rate * trust * beta * directed_speed
        gain = base + adaptive
        alpha = gain / (1. + gain)
        # At sparse frame rates backward Euler lags deliberate motion even
        # with a high adaptive cutoff. Use the exact speed-dependent decay for
        # coherent motion, retaining the original pole for fixed-cutoff tuning.
        moving_alpha = 1. - np.exp(-adaptive) / (1. + base)
        step = (alpha + coherence**2 * (moving_alpha - alpha)) * delta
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
        self.held = self.palm_frame = None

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

        # Smooth successive exposures about the fixed stereo midpoint. Averaging
        # native camera coordinates across a change of tilt creates a false rise.
        level = result.get('T_level_from_camera_mm')
        palm_frame = (level is not None, result.get('workspace_calibration', {}).get('generation'))
        if self.palm_frame != palm_frame:
            self.palm, self.wrist = OneEuro(), OneEuro()
            self.palm_frame = palm_frame
        palm, axes = np.asarray(fit['palm_mm']), np.asarray(fit['orientation'])
        if level is not None:
            level = np.asarray(level)
            rotation, shift = level[:3, :3], level[:3, 3]
            palm, axes = rotation @ palm + shift, rotation @ axes
        palm = self.palm.update(palm / 1000., t,
                                settings['min_cutoff'], settings['beta'] / POSITION_UNIT_M, trust('position')) * 1000.
        axes = self.wrist.update(Rotation.from_matrix(axes), t,
                                 settings['min_cutoff'], settings['beta'], trust('orientation')).as_matrix()
        if level is not None:
            palm, axes = rotation.T @ (palm - shift), rotation.T @ axes
        correction = axes @ palm_axes(hand['joints']).T
        center = hand['joints'][PALM_JOINTS].mean(axis=0)
        def place(points):
            return ((points - center) @ correction.T * 1000. + palm).tolist()
        pose = dict(valid=True, palm_mm=palm.tolist(), orientation=axes.tolist(), model_rotation=correction.tolist(),
                    confidence=fit['confidence'], joints_mm=place(hand['joints']))
        if include_mesh:
            pose['vertices_mm'] = place(hand['vertices'])
        if 'T_workspace_from_camera_mm' in result:
            pose['workspace'] = transform_fit(pose, np.asarray(result['T_workspace_from_camera_mm']))
        self.held = held_pose(result, pose)
        result['pose_estimate'] = pose
        return hand
