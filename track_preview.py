"""Loopback-only preview of the exact frame used to estimate the displayed pose."""
import json
import struct
import sys
import threading
from time import perf_counter
from urllib.parse import urlsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from track_geometry import palm_axes, registered_vertices_mm
from viewer import EventRate
from one_euro import FilterSettings, PARAMETERS
from workspace_calibration import WorkspaceCalibration, display_frame, transform_fit


PLAYGROUND = Path(__file__).with_name('playground')
ASSETS = {
    '/': ('index.html', 'text/html'),
    '/calibrate': ('index.html', 'text/html'),
    '/playground/monitor.js': ('monitor.js', 'text/javascript'),
    '/playground/console.css': ('console.css', 'text/css'),
    '/playground': ('index.html', 'text/html'),
    '/playground/': ('index.html', 'text/html'),
    '/playground/filter-controls.js': ('filter-controls.js', 'text/javascript'),
    '/playground/arm': ('index.html', 'text/html'),
    '/playground/arm-controls': ('arm.html', 'text/html'),
    '/playground/arm-view.js': ('arm-view.js', 'text/javascript'),
    '/playground/diff-ik.js': ('diff-ik.js', 'text/javascript'),
    '/playground/panda.mjb.gz': ('panda/panda.mjb.gz', 'application/octet-stream'),
    '/playground/app.js': ('app.js', 'text/javascript'),
    '/playground/profile.js': ('profile.js', 'text/javascript'),
    '/playground/stream.js': ('stream.js', 'text/javascript'),
    '/playground/hand.js': ('hand.js', 'text/javascript'),
    '/playground/mujoco.js': ('node_modules/@mujoco/mujoco/mujoco.js', 'text/javascript'),
    '/playground/mujoco.wasm': ('node_modules/@mujoco/mujoco/mujoco.wasm', 'application/wasm'),
    '/playground/three.module.js': ('node_modules/three/build/three.module.js', 'text/javascript'),
    '/playground/three.core.js': ('node_modules/three/build/three.core.js', 'text/javascript'),
    '/playground/OrbitControls.js': ('node_modules/three/examples/jsm/controls/OrbitControls.js',
                                    'text/javascript'),
}


def playground_pose(result, hand, *, arrays=False):
    if result is None:
        return {'status': 'waiting'}
    if hand is None:
        return {'status': 'no_right_hand'}

    calibration = result.get('workspace_calibration', {})
    frame, transform = display_frame(result)
    if frame != 'camera' and transform is None:
        return {'status': 'no_pitch'}
    method = result.get('placement_method')
    held = result.get('held_pose_estimate', result.get('held_stereo_pose', {}))
    stored = {}
    if method is not None:
        fit = result.get('pose_estimate') or result['methods'][method]
        if frame == 'workspace':
            stored = fit.get('workspace', {})
        depth = fit['palm_mm'][2]
        placement = 'stereo' if fit['confidence']['position'] == 'supported' else 'weak_stereo'
    elif (held and held.get('generation', calibration.get('generation')) == calibration.get('generation')
          and (frame == 'camera' or frame in held)):
        depth = held['palm_mm'][2]
        if frame != 'camera':
            held = held[frame]
        transform = None  # The held orientation and center already use the capture's display frame.
        fit = {'palm_mm': held['palm_mm'],
               'model_rotation': np.asarray(held['orientation']) @ palm_axes(hand['joints']).T}
        placement = 'held'
    else:
        # A display anchor, never exported as a stereo measurement.
        fit = {'palm_mm': [0., 0., 400.], 'model_rotation': np.eye(3)}
        depth = fit['palm_mm'][2]
        placement = 'unlocated'
    palm = stored.get('palm_mm', fit['palm_mm'])
    if transform is not None and 'palm_mm' not in stored:
        palm = transform[:3, :3] @ palm + transform[:3, 3]
    vertices = stored.get('vertices_mm', fit.get('vertices_mm'))
    if vertices is None:
        vertices = registered_vertices_mm(hand, fit)
    if transform is not None and 'vertices_mm' not in stored:
        vertices = np.asarray(vertices) @ transform[:3, :3].T + transform[:3, 3]
    faces = np.asarray(hand['faces']).ravel()
    return {'status': 'tracking', 'sequence': result['sequence'], 'method': method,
            'placement': placement, 'palm_depth_mm': depth, 'palm_mm': np.asarray(palm).tolist(),
            'generation': calibration.get('generation'),
            'frame': {'workspace': 'calibrated_workspace', 'camera': 'native_wide_camera'}.get(frame, frame),
            'vertices_mm': vertices if arrays else np.asarray(vertices).tolist(),
            'triangles': faces if arrays else faces.tolist()}


def arm_target(result, published):
    if not result or not result.get('placement_method'):
        return {'status': 'waiting'}
    fit = result.get('pose_estimate') or result['methods'][result['placement_method']]
    calibration = result.get('workspace_calibration', {})
    frame, transform = display_frame(result)
    if frame == 'workspace':
        if 'workspace' not in fit:
            return {'status': 'no_pitch'}
        pose = fit['workspace']
    elif transform is not None:
        pose = transform_fit({k: fit[k] for k in ('palm_mm', 'orientation')}, transform)
    elif frame != 'camera':
        return {'status': 'no_pitch'}
    else:
        pose = fit
    timing = result.get('host_timing_ms', {})
    captured = timing.get('capture', timing.get('pair_ready', published))
    pts = result['pts'][result['wide_index']]
    return dict(status='tracking', confidence=fit['confidence']['position'], position=pose['palm_mm'], orientation=pose['orientation'],
                frame=frame, generation=calibration.get('generation'),
                sample_ms=1000. * pts[0] / pts[1], capture_host_ms=captured, published_host_ms=published)


def add_profile(packet, result, published):
    if result is None:
        return
    method = result.get('placement_method') or next(iter(result['methods']))
    packet['sequence'] = result['sequence']
    packet['profile'] = {
        'host': {**result.get('host_timing_ms', {}), 'published': published},
        'stages': {**result['timing_ms'], **result['methods'][method].get('timing_ms', {})},
        'reason': result['methods'][method]['reason'],
    }
    flags = {k: bool(result[k]) for k in ('crop_speculation_hit', 'full_hand_grid') if k in result}
    if flags:
        packet['profile']['flags'] = flags


def mesh_frame(result, hand, published, profile, last_faces):
    packet = playground_pose(result, hand, arrays=True)
    if profile:
        add_profile(packet, result, published)
    vertices = np.asarray(packet.pop('vertices_mm', ()), dtype='<f4').ravel()
    faces = packet.pop('triangles', None)
    indices = b''
    if faces is not None and not np.array_equal(faces, last_faces):
        indices = np.asarray(faces, dtype='<u4').tobytes()
        last_faces = faces.copy()
    return encode_frame(packet, vertices.tobytes(), indices), last_faces


def encode_frame(packet, vertices=b'', indices=b''):
    # Little-endian uint32 lengths. Pad metadata so both arrays are aligned.
    meta = json.dumps(packet, separators=(',', ':'), allow_nan=False).encode()
    meta += b' ' * (-len(meta) % 4)
    size = 8 + len(meta) + len(vertices) + len(indices)
    return struct.pack('<III', size, len(meta), len(vertices) // 4) + meta + vertices + indices


def label(im, msg, y, scale=.6):
    cv2.putText(im, msg, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), 4, cv2.LINE_AA)
    cv2.putText(im, msg, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (240,248,250), 1, cv2.LINE_AA)


def skeleton(im, points, color):
    if not np.isfinite(points).all():
        return
    points = np.rint(points).astype('int32')
    for start in (1, 5, 9, 13, 17):
        cv2.polylines(im, [points[[0, start, start+1, start+2, start+3]]],
                      False, color, 2, cv2.LINE_AA)


def wide_image(rgb):
    from track_io import NV12View
    h, w = rgb.shape[:2]
    width = min(800, w)
    size = (width, round(h * width / w))
    scale = width / w
    shift = np.zeros(2)
    if isinstance(rgb, NV12View):
        frame = rgb.preview_bgr(size)
    else:
        frame = cv2.cvtColor(cv2.resize(rgb, size), cv2.COLOR_RGB2BGR)
    return frame, scale, shift


def jpeg_bytes(frame):
    ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError('Could not encode preview')
    return jpeg.tobytes()


def draw_registered(frame, pose, intrinsics, dist, scale, shift, color):
    xyz = np.vstack((pose['joints_mm'], pose['palm_mm']))
    uv = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), np.array(intrinsics),
                           None if dist is None else np.asarray(dist))[0].reshape(-1, 2)
    pixels = uv * scale + shift
    skeleton(frame, pixels[:-1], color)
    cv2.circle(frame, tuple(np.rint(pixels[-1]).astype(int)), 5, color, -1, cv2.LINE_AA)


def camera_diagnostics(result):
    method = result.get('placement_method')
    fit = result['methods'].get(method, {})
    pose = result.get('pose_estimate') or fit
    held = result.get('held_pose_estimate') or result.get('held_stereo_pose')
    timing = result.get('host_timing_ms', {})
    half = timing.get('phone_clock_half_rtt')
    warning = ''
    if not fit:
        reasons = {f.get('reason') for f in result['methods'].values()}
        if 'no_right_hand' in reasons:
            warning = 'No right hand detected'
        elif held:
            warning = 'Stereo lost · holding last depth'
        else:
            warning = 'Stereo depth unavailable'
    elif fit['confidence']['position'] != 'supported':
        warning = 'Limited stereo support'
    if result.get('workspace_calibration', {}).get('stage') == 'ready' and 'T_workspace_from_camera_mm' not in result:
        warning = 'Waiting for phone motion'
    return dict(sequence=result['sequence'], warning=warning,
                palm_depth_mm=pose['palm_mm'][2] if pose else None,
                held_depth_mm=held['palm_mm'][2] if held and not fit else None,
                mean_error_mm=fit.get('diagnostics', {}).get('mean_surface_error_mm'),
                usb_rtt_ms=2 * half if half is not None else None,
                capture_to_pose_ms=(timing['track_end'] - timing['capture']
                                    if 'capture' in timing and 'track_end' in timing else None))


def camera_image(result, state, rgb, hand, crop, disparities, intrinsics, dist, *, show_disparity=False):
    frame, scale, shift = wide_image(rgb)
    if hand is not None:
        skeleton(frame, np.asarray(hand['joints2d']) * scale + shift, (90, 210, 255))
    method = result.get('placement_method')
    if method:
        pose = result.get('pose_estimate') or result['methods'][method]
        draw_registered(frame, pose, intrinsics, dist, scale, shift, (146, 235, 83))
    if show_disparity and disparities:
        name = method or next(iter(disparities))
        tile = disparity_tile(crop, disparities[name], result['methods'][name])
        h, w = frame.shape[:2]
        zoom = min(.32 * h / tile.shape[0], .32 * w / tile.shape[1])
        tile = cv2.resize(tile, (max(1, round(tile.shape[1]*zoom)), max(1, round(tile.shape[0]*zoom))),
                          interpolation=cv2.INTER_NEAREST)
        frame[h-tile.shape[0]:, w-tile.shape[1]:] = tile
    return jpeg_bytes(frame)


def disparity_tile(crop, d, fit):
    valid = crop.mask & np.isfinite(d) & (d > 0)
    palette = np.zeros_like(d, dtype=np.uint8)
    if valid.any():
        disparity_scale = np.percentile(d[valid], 98)
        palette[valid] = np.clip(255*d[valid]/disparity_scale, 0, 255).astype(np.uint8)
    tile = cv2.applyColorMap(palette, cv2.COLORMAP_TURBO)
    tile[~valid] = (22,22,22)
    for point in fit.get('diagnostics', {}).get('accepted_crop_xy', ()):
        cv2.circle(tile, tuple(point), 1, (255,255,255), -1)
    # The wide camera can lie to the right of its partner; numerically positive
    # disparity then requires a 180-degree rectified image. Show native roll here.
    axis = crop.rig.rot[0]
    turns = round(np.arctan2(axis[1], axis[0]) / (np.pi / 2))
    return np.ascontiguousarray(np.rot90(tile, k=-turns))


def preview_image(result, rgb, hand, crop, disparities, intrinsics, dist):
    frame, scale, shift = wide_image(rgb)
    width = frame.shape[1]
    if hand is not None:
        skeleton(frame, np.asarray(hand['joints2d']) * scale, (90, 210, 255))
    tiles = [frame]
    label(frame, f"Wide camera  |  {result['skeleton']}  |  frame {result['sequence']}", 26)
    for index, (name, fit) in enumerate(result['methods'].items()):
        color = (146, 235, 83) if index == 0 else (255, 200, 86)
        text = fit['reason']
        if fit['valid']:
            pose = result.get('pose_estimate', fit) if name == result.get('placement_method') else fit
            palm = np.asarray(pose['palm_mm'])
            draw_registered(frame, pose, intrinsics, dist, scale, shift, color)
            text = 'XYZ  ' + '  '.join(f'{v:.0f}' for v in palm) + ' mm'
            if fit['confidence']['position'] != 'supported':
                text += ' (weak stereo)'
        label(frame, f'{name}: {text}', 52+index*25)
        if name not in disparities:
            continue
        tile = disparity_tile(crop, disparities[name], fit)
        # Retain the crop's aspect ratio. All panels have the same height.
        h = frame.shape[0]
        factor = min(h / tile.shape[0], width / tile.shape[1])
        tile = cv2.resize(tile, (max(1,round(tile.shape[1]*factor)), max(1,round(tile.shape[0]*factor))),
                          interpolation=cv2.INTER_NEAREST)
        tile = cv2.copyMakeBorder(tile, 0,h-tile.shape[0],0,0,cv2.BORDER_CONSTANT)
        label(tile, name + ' disparity', 26)
        tiles.append(tile)
    return jpeg_bytes(np.hstack(tiles))


class Preview:
    def __init__(self, port, calibration=None, filter_settings=None):
        preview = self
        calibration = calibration or WorkspaceCalibration()
        filter_settings = filter_settings or FilterSettings()
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path == '/one-euro':
                    if self.headers.get_content_type() != 'application/json':
                        return self.send_error(415, 'Expected JSON')
                    try:
                        size = int(self.headers.get('Content-Length', '0'))
                        if not 0 < size <= 2048:
                            raise ValueError('Invalid request length')
                        settings = filter_settings.update(json.loads(self.rfile.read(size)))
                    except (ValueError, UnicodeDecodeError) as error:
                        return self.send_error(400, str(error))
                    return self.reply(200, 'application/json', json.dumps(settings).encode())
                if self.path not in ('/calibration/start', '/calibration/cancel', '/calibration/capture'):
                    return self.send_error(404)
                origin = self.headers.get('Origin')
                if origin is not None and origin != 'http://' + self.headers.get('Host', ''):
                    return self.send_error(403)
                if self.path == '/calibration/capture':
                    try:
                        state = calibration.capture(self.headers.get('X-Capture-Stage'))
                    except ValueError as error:
                        return self.reply(409, 'text/plain', str(error).encode())
                    return self.reply(200, 'application/json', json.dumps(state).encode())
                state = calibration.start() if self.path == '/calibration/start' else calibration.cancel()
                return self.reply(200, 'application/json', json.dumps(state).encode())

            def do_GET(self):
                url = urlsplit(self.path)
                if url.path == '/one-euro':
                    settings, _ = filter_settings.snapshot()
                    return self.reply(200, 'application/json', json.dumps(
                        dict(settings=settings, parameters=PARAMETERS)).encode())
                if url.path == '/playground/clock':
                    return self.reply(200, 'application/json', json.dumps(perf_counter() * 1000).encode())
                if url.path == '/playground/arm-targets':
                    return self.stream(False, arm=True)
                if url.path == '/playground/stream':
                    return self.stream(url.query == 'profile')
                if url.path in ASSETS:
                    path, kind = ASSETS[url.path]
                    try:
                        body = (PLAYGROUND / path).read_bytes()
                    except FileNotFoundError:
                        return self.send_error(503, 'Install playground dependencies with npm ci --prefix playground')
                    return self.reply(200, kind, body)
                playground = url.path == '/playground/pose'
                with preview.changed:
                    if playground:
                        preview.changed.wait_for(
                            lambda: preview.etag != self.headers.get('If-None-Match'), timeout=3)
                    display, pose, result, hand = preview.latest
                    published = preview.published
                    fit_rate = preview.fit_rate
                    etag = preview.etag
                code = 200
                if url.path in ('/camera.jpg', '/calibration/frame.jpg'):
                    state = calibration.snapshot()
                    captured = result.get('workspace_calibration', {}) if result else {}
                    body = b''
                    diagnostics = None
                    stale = url.path == '/camera.jpg' and perf_counter() * 1000 - published > 1500
                    if not display or stale or state['generation'] != captured.get('generation'):
                        code = 204
                    else:
                        state = captured
                        if self.headers.get('If-None-Match') == etag:
                            code = 304
                        elif url.path == '/camera.jpg':
                            body = camera_image(result, state, *display, show_disparity=url.query == 'disparity')
                            diagnostics = camera_diagnostics(result)
                            diagnostics.update(incoming_camera_fps=result.get('incoming_camera_fps'), fit_control_hz=fit_rate)
                        else:
                            body = jpeg_bytes(wide_image(display[0])[0])
                    return self.reply(code, 'image/jpeg', body, etag, state, diagnostics)
                if self.path == '/pose.json':
                    body, kind = pose, 'application/json'
                elif self.path == '/frame.jpg':
                    kind = 'image/jpeg'
                    if display and self.headers.get('If-None-Match') == etag:
                        body, code = b'', 304
                    else:
                        body = preview_image(result, *display) if display else b''
                elif playground:
                    kind = 'application/json'
                    if self.headers.get('If-None-Match') == etag:
                        body, code = b'', 304
                    else:
                        packet = playground_pose(result, hand)
                        if url.query == 'profile':
                            add_profile(packet, result, published)
                        body = json.dumps(packet, separators=(',', ':'), allow_nan=False).encode()
                else:
                    return self.send_error(404)
                self.reply(code if body or code == 304 else 204, kind, body, etag)

            def stream(self, profile, arm=False):
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                version = -1
                faces = None
                try:
                    while True:
                        with preview.changed:
                            preview.changed.wait_for(lambda: version != preview.version or preview.closed, timeout=3)
                            if preview.closed:
                                return
                            published = preview.published
                            if version == preview.version:
                                result, hand = None, None  # no recent capture
                            else:
                                version = preview.version
                                _, _, result, hand = preview.latest
                        if arm:
                            frame = encode_frame(arm_target(result, published))
                        else:
                            frame, faces = mesh_frame(result, hand, published, profile, faces)
                        self.wfile.write(frame)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            def reply(self, code, kind, body, etag=None, calibration_state=None, diagnostics=None):
                self.send_response(code)
                self.send_header('Content-Type', kind)
                self.send_header('Cache-Control','no-store')
                if etag:
                    self.send_header('ETag', etag)
                if calibration_state is not None:
                    self.send_header('X-Calibration', json.dumps(calibration_state, allow_nan=False))
                if diagnostics is not None:
                    self.send_header('X-Tracking', json.dumps(diagnostics, allow_nan=False))
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass
        self.changed = threading.Condition()
        self.closed = False
        self.version = 0
        self.clear()
        self.server = ThreadingHTTPServer(('127.0.0.1', port), Handler)

    @property
    def etag(self):
        return f'"{self.version}"'

    def publish(self, display, pose, result, hand):
        with self.changed:
            self.version += 1
            self.latest = (display, pose, result, hand)
            self.published = perf_counter() * 1000
            if result is None:
                self.fit_events = EventRate()
                self.fit_rate = self.last_sequence = None
            else:
                sequence = result['sequence']
                if self.last_sequence is not None and sequence < self.last_sequence:
                    self.fit_events = EventRate()
                fresh = sequence != self.last_sequence and arm_target(result, self.published)['status'] == 'tracking'
                self.fit_rate = self.fit_events.observe(self.published / 1000, fresh)
                self.last_sequence = sequence
            self.changed.notify_all()

    def clear(self):
        self.publish(None, b'', None, None)

    def update(self, result, line, rgb, hand, *display):
        self.publish((rgb, hand, *display), line.encode(), result, hand)

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        print(f'Tracking preview http://127.0.0.1:{self.server.server_port}', file=sys.stderr)
        return self

    def __exit__(self, *args):
        with self.changed:
            self.closed = True
            self.changed.notify_all()
        self.server.shutdown()
        self.server.server_close()
