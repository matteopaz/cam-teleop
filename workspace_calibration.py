"""Hand-guided extrinsics from the native wide camera to the operator's workspace."""
from collections import deque
from threading import Lock

import cv2
import numpy as np

from track_geometry import Rectification


TARGET_MM = 750.
CENTER_RADIUS_MM = 45.
DEPTH_TOLERANCE_MM = 35.
HOLD_SECONDS = 1.25
MAX_GAP_SECONDS = .35
MIN_STROKE_MM = 100.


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
    """Undo the change in camera tilt since the hold, leaving heading set by the gesture."""
    cross = np.cross(gravity, reference)
    cosine = np.clip(gravity @ reference, -1., 1.)
    if cosine < -.99999:  # opposite gravity alone leaves the rotation axis ambiguous
        return None
    skew = np.array([[0., -cross[2], cross[1]], [cross[2], 0., -cross[0]],
                     [-cross[1], cross[0], 0.]])
    return np.eye(3) + skew + skew @ skew / (1. + cosine)


def fingers_flat(joints, axes):
    fingers = np.asarray(joints)[5:21].reshape(4, 4, 3)
    lengths = np.linalg.norm(np.diff(fingers, axis=1), axis=2).sum(axis=1)
    chords = fingers[:, -1] - fingers[:, 0]
    extended = (np.linalg.norm(chords, axis=1) >= .82 * lengths) & (lengths > 0)
    in_plane = np.abs(chords @ axes[:, 2]) <= .45 * lengths
    return np.count_nonzero(extended & in_plane & (chords @ axes[:, 1] > .6 * lengths)) >= 3


def fit_direction(offsets):
    # Least-squares line through the held palm, signed in the direction of travel.
    points = np.asarray(offsets)
    direction = np.linalg.eigh(points.T @ points)[1][:, -1]
    return direction if direction @ points[-1] > 0 else -direction


class ForwardStroke:
    def __init__(self, forward, down):
        self.forward, self.down = forward, down
        self.offsets = []
        self.recent = deque(maxlen=3)
        self.direction = None
        self.travel = 0.
        self.deviated_at = None

    def observe(self, offset, pts):
        """Return True at a sustained turn or reversal. Keep only the straight prefix."""
        self.recent.append(offset)
        if len(self.recent) < 3:
            return False
        # The medoid of three is opposite their longest edge. It is an actual
        # observation, so smoothing cannot invent a position across a corner.
        a, b, c = self.recent
        edges = np.array([b - c, a - c, a - b])
        offset = self.recent[int(np.argmax(np.sum(edges ** 2, axis=1)))]
        distance = np.linalg.norm(offset)
        if not self.offsets and distance < 18:
            self.deviated_at = None
            return False
        heading = self.forward if self.direction is None else self.direction
        along = offset @ heading
        lateral = np.linalg.norm(offset - along * heading)
        # Use the fingers to seed a broad cone, then lock a corridor to the actual stroke.
        width = 12. + .5 * distance if self.direction is None else min(35., 16. + .09 * distance)
        off_path = (along < 0 or distance < self.travel - 20. or lateral > width
                    or abs(offset @ self.down) > 12. + .30 * distance)
        if off_path:
            if self.deviated_at is None:
                self.deviated_at = pts
            return pts - self.deviated_at >= .10
        self.deviated_at = None
        # Sample by distance so a pause adds no weight to the fit.
        if distance >= self.travel + 4.:
            self.offsets.append(offset)
            self.travel = distance
            if self.direction is None and distance >= 55. and len(self.offsets) >= 3:
                self.direction = fit_direction(self.offsets)
        return False


def transform_fit(fit, transform):
    rotation, translation = transform[:3, :3], transform[:3, 3]
    pose = {'orientation': (rotation @ fit['orientation']).tolist()}
    for key in ('palm_mm', 'joints_mm', 'vertices_mm'):
        if key in fit:
            pose[key] = (np.asarray(fit[key]) @ rotation.T + translation).tolist()
    return pose


class WorkspaceCalibration:
    def __init__(self):
        self.lock = Lock()
        self.generation = 0
        self._begin('idle')

    def _begin(self, stage):
        self.generation += 1
        self.stage = stage
        self.rig = self.reference = self.basis = self.stroke = None
        self.center_since = self.last_good = None
        self.retry_reason = ''
        self.hold = []
        self.status = dict(stage=stage, message='', progress=0., generation=self.generation)

    def start(self):
        with self.lock:
            self._begin('center')
            return self.status.copy()

    def reset_stream(self):
        with self.lock:
            active = self.stage in ('center', 'palm', 'forward')
            self._begin('center' if active else 'idle')

    def snapshot(self):
        with self.lock:
            return self.status.copy()

    def _retry(self, status, message):
        self.stage = 'center'
        self.center_since = self.last_good = self.reference = self.stroke = None
        self.hold.clear()
        self.retry_reason = message
        status.update(stage='center', progress=0., retry_reason=message, message='Find the center target.')

    def _hold(self, pts, palm, axes, gravity, status):
        if self.hold:
            correction = reference_rotation(gravity, self.reference)
            if correction is None:
                self._retry(status, 'Center your palm again after moving the phone.')
                return
            point = correction @ (palm - self.rig.baseline_midpoint_mm)
            down, forward = correction @ axes[:, 2], correction @ axes[:, 1]
            _, start, normal, heading = self.hold[0]
            if (np.linalg.norm(point - start) > 20. or down @ normal < np.cos(np.deg2rad(12))
                    or forward @ heading < np.cos(np.deg2rad(15))):
                self.hold.clear()
        if not self.hold:
            self.reference = gravity
            point = palm - self.rig.baseline_midpoint_mm
            down, forward = axes[:, 2], axes[:, 1]
        self.hold.append((pts, point, down, forward))
        duration = pts - self.hold[0][0]
        status.update(progress=min(1., duration / HOLD_SECONDS), message='Hold your palm still.')
        if duration < HOLD_SECONDS or len(self.hold) < 5:
            return
        times, points, normals, headings = zip(*self.hold)
        # Trapezoidal integration over exposure times also works at uneven tracking rates.
        dt = np.diff(times)
        weights = (np.r_[0., dt] + np.r_[dt, 0.]) / 2
        self.stroke_start = np.average(points, axis=0, weights=weights)
        down = unit(np.average(normals, axis=0, weights=weights))
        forward = unit(np.average(headings, axis=0, weights=weights))
        self.stroke = ForwardStroke(forward, down)
        self.hold.clear()
        self.stage = 'forward'
        status.update(stage='forward', progress=0., message='Start moving in the direction your fingers point.')

    def _advance(self, pts, fit, gravity, status, centered):
        if self.stage == 'center':
            if not centered:
                self.center_since = None
                return
            if self.center_since is None:
                self.center_since = pts
            if pts - self.center_since >= .30:
                self.stage = 'palm'
                self.retry_reason = ''
                status.update(stage='palm', progress=0., message='Point your fingers forward and turn your palm down.')
            else:
                status.update(progress=min(1., (pts - self.center_since) / .30), message='Hold at the target.')
            return

        palm, axes = np.asarray(fit['palm_mm']), np.asarray(fit['orientation'])
        if self.stage == 'palm':
            if not centered:
                self._retry(status, 'Bring your palm back to the center target.')
                return
            angle = np.rad2deg(np.arccos(np.clip(axes[:, 2] @ gravity, -1., 1.)))
            status['palm_tilt_deg'] = round(float(angle), 1)
            if angle > 25. or not fingers_flat(fit['joints_mm'], axes):
                self.hold.clear()
                self.reference = None
                status['message'] = 'Face your palm toward the floor and extend your fingers forward.'
                return
            self._hold(pts, palm, axes, gravity, status)
            return

        correction = reference_rotation(gravity, self.reference)
        if correction is None:
            self._retry(status, 'Center your palm again after moving the phone.')
            return
        point = correction @ (palm - self.rig.baseline_midpoint_mm)
        finished = self.stroke.observe(point - self.stroke_start, pts)
        status.update(travel_mm=round(float(self.stroke.travel)), progress=min(1., self.stroke.travel / MIN_STROKE_MM))
        if not finished:
            status['message'] = ('Turn aside or draw back to finish.' if self.stroke.travel >= MIN_STROKE_MM
                                 else 'Continue straight forward.')
            return
        if self.stroke.travel < MIN_STROKE_MM or len(self.stroke.offsets) < 5:
            self._retry(status, 'The straight stroke was too short. Return to center and try again.')
            return
        y = fit_direction(self.stroke.offsets)
        if abs(y @ self.stroke.down) > np.sin(np.deg2rad(25.)):
            self._retry(status, 'The stroke tilted too far up or down. Return to center and try again.')
            return
        x = unit(np.cross(y, -self.stroke.down))
        self.basis = np.array([x, y, np.cross(x, y)])
        self.stage = 'ready'
        status.update(stage='ready', progress=1., message='The calibrated axes are active.')

    def _measure(self, meta, result, distortion, pts, gravity, fit, status):
        wide = result['wide_index']
        if self.rig is None:
            self.rig = Rectification(meta, wide)
        midpoint, normal = self.rig.baseline_midpoint_mm, self.rig.rot[2]
        target = midpoint + TARGET_MM * normal
        points = [target]
        supported = fit is not None and fit['confidence']['position'] == 'supported'
        centered = False
        if supported:
            palm = np.asarray(fit['palm_mm'])
            points.append(palm)
            offset = palm - midpoint
            depth = offset @ normal
            centered = (abs(depth - TARGET_MM) <= DEPTH_TOLERANCE_MM
                        and np.linalg.norm(offset - depth * normal) <= CENTER_RADIUS_MM)
            status['depth_mm'] = round(float(depth), 1)
            status['message'] = ('Move farther from the cameras.' if depth < TARGET_MM - DEPTH_TOLERANCE_MM
                                 else 'Move closer to the cameras.' if depth > TARGET_MM + DEPTH_TOLERANCE_MM
                                 else 'Move your palm marker into the circle.')
        view = meta['views'][wide]
        k = np.asarray(view['K'], dtype=float)
        uv = cv2.projectPoints(np.asarray(points, dtype=float), np.zeros(3), np.zeros(3), k,
                               None if distortion is None else np.asarray(distortion))[0].reshape(-1, 2)
        status.update(target_px=uv[0].tolist(), radius_px=float(k[0, 0] * CENTER_RADIUS_MM / target[2]))
        if supported:
            status['palm_px'] = uv[1].tolist()
        if self.last_good is not None and pts - self.last_good > MAX_GAP_SECONDS:
            if self.stage == 'forward':
                self._retry(status, 'Tracking was interrupted. Return to center to repeat the stroke.')
                return
            self.center_since = self.reference = None
            self.hold.clear()
        if gravity is None or not supported:
            status['message'] = ('Waiting for phone motion at this exposure.' if gravity is None else
                                 'Keep your right hand visible to both cameras for a reliable depth measurement.')
            return
        if self.last_good is None or pts > self.last_good:
            self.last_good = pts
            self._advance(pts, fit, gravity, status, centered)

    def update(self, meta, result, distortion, pts):
        with self.lock:
            status = dict(stage=self.stage, progress=0., message='', generation=self.generation)
            result['workspace_calibration'] = status
            if self.stage == 'idle':
                return
            gravity = camera_gravity(meta)
            if gravity is not None:
                status['pitch_deg'] = round(float(meta['pitchDeg']), 1)
            method = result.get('placement_method')
            fit = result['methods'].get(method)
            if self.stage != 'ready':
                self._measure(meta, result, distortion, pts, gravity, fit, status)
                if self.retry_reason:
                    status['retry_reason'] = self.retry_reason
            if self.stage == 'ready':
                correction = None if gravity is None else reference_rotation(gravity, self.reference)
                if correction is None:
                    status['message'] = 'Waiting for valid phone tilt before publishing a workspace pose.'
                else:
                    # The 750 mm target at the reference exposure is workspace zero.
                    rotation = self.basis @ correction
                    transform = np.eye(4)
                    transform[:3, :3] = rotation
                    target = TARGET_MM * self.rig.rot[2]
                    transform[:3, 3] = -(self.basis @ target + rotation @ self.rig.baseline_midpoint_mm)
                    result['T_workspace_from_camera_mm'] = transform.tolist()
                    for measured in result['methods'].values():
                        if measured['valid']:
                            measured['workspace'] = transform_fit(measured, transform)
                    if fit is not None:
                        status['palm_workspace_mm'] = fit['workspace']['palm_mm']
                    status.update(progress=1., message='The calibrated axes are active.')
            self.status = status
