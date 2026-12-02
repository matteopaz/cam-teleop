"""Hand-guided extrinsics from the native wide camera to the operator's workspace."""
from threading import Lock
from time import monotonic

import numpy as np

from track_geometry import Rectification


def unit(vector):
    return vector / np.linalg.norm(vector)


def camera_gravity(meta):
    """Gravity at exposure in native wide-camera axes, with upright landscape legacy support."""
    pitch, offset = meta.get('pitchDeg'), meta.get('motionOffsetMs')
    if (pitch is None or offset is None or not np.isfinite([pitch, offset]).all()
            or abs(pitch) > 90 or abs(offset) > 50):
        return None
    if 'gravityCamera' in meta:
        g = np.asarray(meta['gravityCamera'], dtype=float)
        if g.shape != (3,) or not np.isfinite(g).all() or np.linalg.norm(g) < .5:
            return None
        return unit(g)
    angle = np.deg2rad(pitch)
    return np.array([0., np.cos(angle), -np.sin(angle)])


def reference_rotation(gravity, reference):
    """Undo the change in camera tilt since the reference exposure."""
    cross = np.cross(gravity, reference)
    cosine = np.clip(gravity @ reference, -1., 1.)
    if cosine < -.99999:  # opposite gravity alone leaves the rotation axis ambiguous
        return None
    skew = np.array([[0., -cross[2], cross[1]], [cross[2], 0., -cross[0]],
                     [-cross[1], cross[0], 0.]])
    return np.eye(3) + skew + skew @ skew / (1. + cosine)


def level_basis(gravity):
    """Choose an initial horizontal heading for feedback before a stroke is available."""
    up = -gravity
    right = np.cross([0., 0., 1.], up)
    if np.linalg.norm(right) < .05:  # the camera looks nearly straight up or down
        right = np.array([1., 0., 0.]) - up[0] * up
    right = unit(right)
    return np.array([right, np.cross(up, right), up])


def stroke_transform(forward, down, origin):
    # Preserve all three measured components of forward. Orthogonalize the
    # palm normal against it so the observed rise determines the fitted pitch.
    right = np.cross(forward, -down)
    if np.linalg.norm(right) < .25:  # near-parallel measurements cannot resolve roll
        return None
    right = unit(right)
    up = np.cross(right, forward)
    # These observations are already gravity-aligned. A reversed palm normal
    # should still define the same plane, with +Z pointing toward physical up.
    if up[2] < 0:
        right, up = -right, -up
    transform = np.eye(4)
    transform[:3, :3] = [right, forward, up]
    transform[:3, 3] = -transform[:3, :3] @ origin
    return transform


def transform_fit(fit, transform):
    rotation, translation = transform[:3, :3], transform[:3, 3]
    pose = {'orientation': (rotation @ fit['orientation']).tolist()}
    for key in ('palm_mm', 'joints_mm', 'vertices_mm'):
        if key in fit:
            pose[key] = (np.asarray(fit[key]) @ rotation.T + translation).tolist()
    return pose


def display_frame(result):
    """Return the active 3D frame and its transform from the native wide camera."""
    status = result.get('workspace_calibration', {})
    if status.get('stage') == 'ready':
        name, key = 'workspace', 'T_workspace_from_camera_mm'
    elif 'T_stroke_from_camera_mm' in result:
        name, key = 'stroke_preview', 'T_stroke_from_camera_mm'
    elif ('T_level_from_camera_mm' in result or status.get('waiting_for_motion')
          or status.get('stage', 'idle') != 'idle'):
        name, key = 'gravity_aligned', 'T_level_from_camera_mm'
    else:
        return 'camera', None
    transform = result.get(key)
    return name, None if transform is None else np.asarray(transform)


def held_pose(result, fit):
    """Keep the rigid placement in the frame in which it was measured."""
    pose = {key: fit[key] for key in ('palm_mm', 'orientation')}
    frame, transform = display_frame(result)
    if transform is not None:
        pose[frame] = transform_fit(pose, transform)
    pose['sequence'] = result['sequence']
    pose['generation'] = result.get('workspace_calibration', {}).get('generation')
    return pose


class WorkspaceCalibration:
    def __init__(self):
        self.lock = Lock()
        self.generation = 0
        self._begin('idle')

    def _begin(self, stage):
        self.generation += 1
        self.stage = stage
        self.rig = self.reference = self.level_at_reference = None
        self.workspace_from_level = None
        self.saved_workspace = None
        self.sample = None
        self.status = dict(stage=stage, message='', progress=0., generation=self.generation)

    def start(self):
        with self.lock:
            saved = self.saved_workspace
            if self.stage == 'ready':
                saved = (self.rig, self.reference, self.level_at_reference, self.workspace_from_level)
            self._begin('center')
            self.saved_workspace = saved
            return self.status.copy()

    def cancel(self):
        with self.lock:
            if self.stage in ('center', 'palm', 'forward'):
                saved = self.saved_workspace
                self._begin('ready' if saved else 'idle')
                if saved:
                    self.rig, self.reference, self.level_at_reference, self.workspace_from_level = saved
                    self.status.update(progress=1., message='Previous calibration restored.')
            return self.status.copy()

    def reset_stream(self):
        with self.lock:
            active = self.stage in ('center', 'palm', 'forward')
            self._begin('center' if active else 'idle')

    def snapshot(self):
        with self.lock:
            return self.status.copy()

    def _level_transform(self, gravity):
        if self.reference is None:
            self.reference = gravity
            self.level_at_reference = level_basis(gravity)
        correction = reference_rotation(gravity, self.reference)
        if correction is None:
            return None
        level = np.eye(4)
        level[:3, :3] = self.level_at_reference @ correction
        level[:3, 3] = -level[:3, :3] @ self.rig.baseline_midpoint_mm
        return level

    def capture(self, stage):
        with self.lock:
            if stage != self.stage or stage not in ('center', 'forward'):
                return self.status.copy()
            if self.sample is None or monotonic() - self.sample[0] > .5:
                raise ValueError('Show your right hand in both cameras, then press Space.')
            _, point, down = self.sample
            if stage == 'center':
                self.stroke_start, self.down = point, down
                self.stage = 'forward'
                message = 'Move forward, then press Space.'
            else:
                delta = point - self.stroke_start
                if not np.any(delta):
                    raise ValueError('Both captures are at the same point. Move forward and press Space.')
                transform = stroke_transform(unit(delta), self.down, self.stroke_start)
                if transform is None:
                    raise ValueError('Move forward along your palm, then press Space again.')
                self.workspace_from_level = transform
                self.saved_workspace = None
                self.stage = 'ready'
                message = 'Workspace calibrated.'
            self.sample = None
            self.generation += 1
            self.status = dict(stage=self.stage, message=message, progress=float(self.stage == 'ready'),
                               generation=self.generation)
            return self.status.copy()

    def _measure(self, level, fit, status):
        self.sample = None
        if level is not None and fit is not None and fit.get('valid'):
            palm = np.asarray(fit['palm_mm'])
            point = level[:3, :3] @ palm + level[:3, 3]
            down = level[:3, :3] @ np.asarray(fit['orientation'])[:, 2]
            if np.isfinite(point).all() and np.isfinite(down).all():
                self.sample = (monotonic(), point, down)
        status['message'] = ('Center your hand flat, palm down, then press Space.' if self.stage == 'center'
                             else 'Move forward, then press Space.')

    def update(self, meta, result, distortion, pts):
        with self.lock:
            status = dict(stage=self.stage, progress=0., message='', generation=self.generation)
            result['workspace_calibration'] = status
            gravity = camera_gravity(meta)
            if self.rig is None and (gravity is not None or self.stage != 'idle'):
                self.rig = Rectification(meta, result['wide_index'])
            level = None
            if gravity is not None:
                phone_pitch = round(float(meta['pitchDeg']), 1)
                status['phone_pitch_deg'] = phone_pitch
                level = self._level_transform(gravity)
                if level is not None:
                    status.update(pitch_deg=phone_pitch, pitch_source='phone')
                    result['T_level_from_camera_mm'] = level.tolist()
                elif self.stage != 'ready':
                    self._begin('idle' if self.stage == 'idle' else 'center')
                    status.update(stage=self.stage, generation=self.generation, message='Phone turned. Reacquiring tilt.')
                    self.status = status
                    return
            if level is None and (self.reference is not None or self.stage != 'idle'):
                status['waiting_for_motion'] = True
            method = result.get('placement_method')
            fit = result['methods'].get(method)
            if self.stage in ('center', 'palm', 'forward'):
                self._measure(level, fit, status)
            measured_frame = self.workspace_from_level
            if measured_frame is not None and level is not None:
                # Compose the measured extrinsics with the tilt at this exposure.
                # The elevation of the wide camera's optical axis is its signed pitch.
                transform = measured_frame @ level
                optical = transform[:3, 2]
                pitch = np.rad2deg(np.arctan2(optical[2], np.hypot(optical[0], optical[1])))
                status.update(pitch_deg=round(float(pitch), 1), pitch_source='stroke')
                key = 'T_workspace_from_camera_mm' if self.stage == 'ready' else 'T_stroke_from_camera_mm'
                result[key] = transform.tolist()
                if self.stage == 'ready':
                    for measured in result['methods'].values():
                        if measured['valid']:
                            measured['workspace'] = transform_fit(measured, transform)
                    if fit is not None:
                        status['palm_workspace_mm'] = fit['workspace']['palm_mm']
                    status.update(progress=1., message='The calibrated axes are active.')
            elif self.stage == 'ready':
                status['message'] = 'Waiting for valid phone tilt before publishing a workspace pose.'
            self.status = status
