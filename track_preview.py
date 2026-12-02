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


PAGE = b"""<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Right hand tracking</title>
<style>body{margin:0;background:#111;color:white;font:16px system-ui}img{display:block;width:100%;
height:100vh;object-fit:contain}output{position:fixed;top:1em;left:1em}
a{position:fixed;right:1em;top:1em;color:white;background:#222;padding:.5em .8em;border-radius:5px}</style>
<img alt="Wide camera skeleton and rectified stereo disparity"><output>Waiting for tracking</output>
<a href="/playground">Hand playground</a>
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

    method = result.get('placement_method')
    if method is not None:
        fit = result['methods'][method]
        placement = 'stereo' if fit['confidence']['position'] == 'supported' else 'weak_stereo'
    elif 'held_stereo_pose' in result:
        held = result['held_stereo_pose']
        fit = {'palm_mm': held['palm_mm'],
               'model_rotation': np.asarray(held['orientation']) @ palm_axes(hand['joints']).T}
        placement = 'held'
    else:
        # A display anchor, never exported as a stereo measurement.
        fit = {'palm_mm': [0., 0., 400.], 'model_rotation': np.eye(3)}
        placement = 'unlocated'
    vertices = fit.get('vertices_mm')
    if vertices is None:
        vertices = registered_vertices_mm(hand, fit)
    faces = np.asarray(hand['faces']).ravel()
    return {'status': 'tracking', 'sequence': result['sequence'], 'method': method,
            'placement': placement, 'palm_depth_mm': fit['palm_mm'][2],
            'vertices_mm': vertices if arrays else np.asarray(vertices).tolist(),
            'triangles': faces if arrays else faces.tolist()}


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
    # Little-endian uint32 lengths. Pad metadata so both arrays are aligned.
    meta = json.dumps(packet, separators=(',', ':'), allow_nan=False).encode()
    meta += b' ' * (-len(meta) % 4)
    size = 8 + len(meta) + vertices.nbytes + len(indices)
    return struct.pack('<III', size, len(meta), len(vertices)) + meta + vertices.tobytes() + indices, last_faces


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


def preview_image(result, rgb, hand, crop, disparities, intrinsics, dist):
    from track_io import NV12View
    if isinstance(rgb, NV12View):
        rgb = rgb.rgb()
    width = min(800, rgb.shape[1])
    scale = width / rgb.shape[1]
    frame = cv2.cvtColor(cv2.resize(rgb, (width, round(rgb.shape[0]*scale))), cv2.COLOR_RGB2BGR)
    if hand is not None:
        skeleton(frame, np.asarray(hand['joints2d']) * scale, (90, 210, 255))
    tiles = [frame]
    label(frame, f"Wide camera  |  {result['skeleton']}  |  frame {result['sequence']}", 26)
    for index, (name, fit) in enumerate(result['methods'].items()):
        color = (146, 235, 83) if index == 0 else (255, 200, 86)
        text = fit['reason']
        if fit['valid']:
            palm = np.asarray(fit['palm_mm'])
            xyz = np.vstack((fit['joints_mm'], palm))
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
            scale = np.percentile(d[valid], 98)
            palette[valid] = np.clip(255*d[valid]/scale, 0, 255).astype(np.uint8)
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
    ok, jpeg = cv2.imencode('.jpg', np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError('Could not encode preview')
    return jpeg.tobytes()


class Preview:
    def __init__(self, port):
        preview = self
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                url = urlsplit(self.path)
                if url.path == '/playground/clock':
                    return self.reply(200, 'application/json', json.dumps(perf_counter() * 1000).encode())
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

            def stream(self, profile):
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
                        frame, faces = mesh_frame(result, hand, published, profile, faces)
                        self.wfile.write(frame)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            def reply(self, code, kind, body, etag=None):
                self.send_response(code)
                self.send_header('Content-Type', kind)
                self.send_header('Cache-Control','no-store')
                if etag:
                    self.send_header('ETag', etag)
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
