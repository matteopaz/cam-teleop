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

from track_geometry import PALM_JOINTS, palm_axes, registered_vertices_mm
from one_euro import FilterSettings, PARAMETERS
from workspace_calibration import DEPTH_TOLERANCE_MM, TARGET_MM, WorkspaceCalibration


PAGE = b"""<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Right hand tracking</title>
<style>body{margin:0;background:#111;color:white;font:16px system-ui}img{display:block;width:100%;
height:100vh;object-fit:contain}output{position:fixed;top:1em;left:1em}
nav{position:fixed;right:1em;top:1em;display:flex;gap:.5em}a{color:white;background:#222;padding:.5em .8em;border-radius:5px}</style>
<img alt="Wide camera skeleton and rectified stereo disparity"><output>Waiting for tracking</output>
<nav><a href="/playground/arm">Robot arm</a><a href="/calibrate">Calibrate workspace</a><a href="/playground">Hand playground</a></nav>
<script>
async function watch(){
 const im=document.querySelector('img'), msg=document.querySelector('output');
 let last='';
 for(;;){try{
   const r=await fetch('/frame.jpg',{headers:{'If-None-Match':last}});
   if(r.status===204){im.removeAttribute('src');msg.textContent='Waiting for tracking';last=''}
   if(r.status===200){const old=im.src; im.src=URL.createObjectURL(await r.blob());
     if(old.startsWith('blob:')) URL.revokeObjectURL(old); last=r.headers.get('ETag');msg.textContent=''}
 }catch{msg.textContent='Tracker disconnected'} await new Promise(r=>setTimeout(r,80))}
}watch()</script></html>"""


PLAYGROUND = Path(__file__).with_name('playground')
ASSETS = {
    '/playground': ('index.html', 'text/html'),
    '/playground/': ('index.html', 'text/html'),
    '/playground/filter-controls.js': ('filter-controls.js', 'text/javascript'),
    '/playground/arm': ('arm.html', 'text/html'),
    '/playground/arm-view.js': ('arm-view.js', 'text/javascript'),
    '/playground/diff-ik.js': ('diff-ik.js', 'text/javascript'),
    '/playground/iiwa.xml': ('iiwa.xml', 'application/xml'),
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

    calibrated = result.get('workspace_calibration', {}).get('stage') == 'ready'
    transform = result.get('T_workspace_from_camera_mm')
    if calibrated and transform is None:
        return {'status': 'no_pitch'}
    method = result.get('placement_method')
    held = result.get('held_pose_estimate', result.get('held_stereo_pose', {}))
    vertices_in_workspace = False
    if method is not None:
        fit = result.get('pose_estimate') or result['methods'][method]
        depth = fit['palm_mm'][2]
        placement = 'stereo' if fit['confidence']['position'] == 'supported' else 'weak_stereo'
    elif held and (not calibrated or 'workspace' in held):
        depth = held['palm_mm'][2]
        if calibrated:
            held = held['workspace']
            vertices_in_workspace = True
        fit = {'palm_mm': held['palm_mm'],
               'model_rotation': np.asarray(held['orientation']) @ palm_axes(hand['joints']).T}
        placement = 'held'
    else:
        # A display anchor, never exported as a stereo measurement.
        fit = {'palm_mm': [0., 0., 400.], 'model_rotation': np.eye(3)}
        depth = fit['palm_mm'][2]
        placement = 'unlocated'
    if calibrated and 'vertices_mm' in fit.get('workspace', {}):
        vertices = fit['workspace']['vertices_mm']
        vertices_in_workspace = True
    else:
        vertices = fit.get('vertices_mm')
    if vertices is None:
        vertices = registered_vertices_mm(hand, fit)
    if calibrated and not vertices_in_workspace:
        transform = np.asarray(transform)
        vertices = np.asarray(vertices) @ transform[:3, :3].T + transform[:3, 3]
    faces = np.asarray(hand['faces']).ravel()
    return {'status': 'tracking', 'sequence': result['sequence'], 'method': method,
            'placement': placement, 'palm_depth_mm': depth,
            'frame': 'calibrated_workspace' if calibrated else 'native_wide_camera',
            'vertices_mm': vertices if arrays else np.asarray(vertices).tolist(),
            'triangles': faces if arrays else faces.tolist()}


def arm_target(result, published):
    if not result or not result.get('placement_method'):
        return {'status': 'waiting'}
    fit = result.get('pose_estimate') or result['methods'][result['placement_method']]
    if fit['confidence']['position'] != 'supported':
        return {'status': 'weak'}
    calibration = result.get('workspace_calibration', {})
    calibrated = calibration.get('stage') == 'ready'
    if calibrated:
        if 'workspace' not in fit:
            return {'status': 'no_pitch'}
        pose = fit['workspace']
    else:
        pose = fit
    timing = result.get('host_timing_ms', {})
    captured = timing.get('capture', timing.get('pair_ready', published))
    pts = result['pts'][result['wide_index']]
    return dict(status='tracking', position=pose['palm_mm'], orientation=pose['orientation'],
                frame='workspace' if calibrated else 'camera', generation=calibration.get('generation'),
                sample_ms=1000. * pts[0] / pts[1], capture_host_ms=captured)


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


def wide_image(rgb, center_px=None):
    from track_io import NV12View
    if isinstance(rgb, NV12View):
        rgb = rgb.rgb()
    h, w = rgb.shape[:2]
    width = min(800, w)
    size = (width, round(h * width / w))
    scale = width / w
    shift = np.zeros(2)
    if center_px is not None:
        center = np.asarray(center_px)
        margin = np.minimum(center + .5, np.array([w, h]) - .5 - center)
        if np.all(margin > 0.):
            # Frame the projected stereo target at screen center with the largest
            # same-aspect crop fully covered by this lens, in one resampling pass.
            scale = float(np.max(size / (2 * margin)))
            shift = (np.asarray(size) - 1) / 2 - scale * center
    if center_px is None:
        frame = cv2.resize(rgb, size)
    else:
        warp = np.column_stack((np.eye(2) * scale, shift))
        frame = cv2.warpAffine(rgb, warp, size)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), scale, shift


def jpeg_bytes(frame):
    ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError('Could not encode preview')
    return jpeg.tobytes()


def calibration_image(rgb, status, hand=None):
    frame, scale, shift = wide_image(rgb, status.get('target_px'))
    if status['stage'] in ('center', 'palm') and 'target_px' in status:
        center = tuple(np.rint(np.asarray(status['target_px']) * scale + shift).astype(int))
        radius = max(6, round(status['radius_px'] * scale))
        cv2.circle(frame, center, radius, (205, 213, 215), 1, cv2.LINE_AA)
        depth = status.get('depth_mm')
        color, factor, gap = (180, 185, 185), 1., 12
        if depth is not None:
            error = depth - TARGET_MM
            excess = max(0., abs(error) - DEPTH_TOLERANCE_MM)
            if not excess:
                color, factor, gap = (153, 237, 109), 1., 0
            else:
                color = (70, 76, 255) if error < 0 else (255, 160, 70)
                factor = np.clip(TARGET_MM / max(1., TARGET_MM + np.sign(error) * excess), .55, 1.9)
                gap = min(32, round(4 + excess / 5))
        arm = max(3, round(radius * factor))
        for quadrant in range(0, 360, 90):
            for stroke, thickness in (((30, 32, 35), 5), (color, 3)):
                cv2.ellipse(frame, center, (arm, arm), 0, quadrant + gap, quadrant + 90 - gap,
                            stroke, thickness, cv2.LINE_AA)
        cv2.drawMarker(frame, center, (225, 230, 230), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
    palm_px = status.get('palm_px')
    if palm_px is None and hand is not None and status['stage'] in ('center', 'palm', 'forward'):
        palm_px = np.asarray(hand['joints2d'])[PALM_JOINTS].mean(axis=0)
    if palm_px is not None and np.isfinite(palm_px).all():
        palm = tuple(np.rint(np.asarray(palm_px) * scale + shift).astype(int))
        cv2.circle(frame, palm, 5, (30, 32, 35), -1, cv2.LINE_AA)
        cv2.circle(frame, palm, 3, (255, 250, 240), -1, cv2.LINE_AA)
    return jpeg_bytes(frame)


def preview_image(result, rgb, hand, crop, disparities, intrinsics, dist):
    frame, scale, _ = wide_image(rgb)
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
            xyz = np.vstack((pose['joints_mm'], palm))
            uv = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), np.array(intrinsics),
                                   None if dist is None else np.asarray(dist))[0].reshape(-1, 2)
            skeleton(frame, uv[:-1] * scale, color)
            cv2.circle(frame, tuple(np.rint(uv[-1]*scale).astype(int)), 6, color, -1)
            text = 'XYZ  ' + '  '.join(f'{v:.0f}' for v in palm) + ' mm'
            if fit['confidence']['position'] != 'supported':
                text += ' (weak stereo)'
        label(frame, f'{name}: {text}', 52+index*25)
        if name not in disparities:
            continue
        d = disparities[name]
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
        tile = np.ascontiguousarray(np.rot90(tile, k=-turns))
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
                if self.path != '/calibration/start':
                    return self.send_error(404)
                origin = self.headers.get('Origin')
                if origin is not None and origin != 'http://' + self.headers.get('Host', ''):
                    return self.send_error(403)
                return self.reply(200, 'application/json', json.dumps(calibration.start()).encode())

            def do_GET(self):
                url = urlsplit(self.path)
                if url.path == '/one-euro':
                    settings, _ = filter_settings.snapshot()
                    return self.reply(200, 'application/json', json.dumps(
                        dict(settings=settings, parameters=PARAMETERS)).encode())
                if url.path == '/calibrate':
                    return self.reply(200, 'text/html', Path(__file__).with_name('calibrate.html').read_bytes())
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
                    etag = preview.etag
                code = 200
                if url.path == '/calibration/frame.jpg':
                    state = calibration.snapshot()
                    captured = result.get('workspace_calibration', {}) if result else {}
                    body = b''
                    if not display or state['generation'] != captured.get('generation'):
                        code = 204
                    else:
                        state = captured
                        if self.headers.get('If-None-Match') == etag:
                            code = 304
                        else:
                            body = calibration_image(display[0], state, hand)
                    return self.reply(code, 'image/jpeg', body, etag, state)
                if self.path == '/':
                    body, kind = PAGE, 'text/html'
                elif self.path == '/pose.json':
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

            def reply(self, code, kind, body, etag=None, calibration_state=None):
                self.send_response(code)
                self.send_header('Content-Type', kind)
                self.send_header('Cache-Control','no-store')
                if etag:
                    self.send_header('ETag', etag)
                if calibration_state is not None:
                    self.send_header('X-Calibration', json.dumps(calibration_state, allow_nan=False))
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
