"""Estimate a rigid pose for a configured right hand using a calibrated stereo pair."""
import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event
import json
import math
from pathlib import Path
import sys
import signal
from time import perf_counter

import numpy as np

from hand_model import HandModel
from one_euro import HandPoseFilter
from stereo_backends import StereoMatcher
from track_geometry import Rectification, StereoRegion, filter_hand_disparity, fit_pose, registered_vertices_mm
from track_io import NV12View, live, nv12_views, replay, rgb_views
from viewer import prioritize_video_thread
from workspace_calibration import WorkspaceCalibration

WIDE = 'AVCaptureDeviceTypeBuiltInWideAngleCamera'


def elapsed(start):
    return round((perf_counter() - start) * 1000, 2)


@dataclass
class PreparedFrame:
    start: float
    meta: dict
    images: list
    result: dict
    distortion: object
    detection: object


@dataclass
class MatchedRegion:
    rectification: Rectification
    region: StereoRegion
    disparity: np.ndarray
    rectification_ms: float
    disparity_ms: float


class Tracker:
    def __init__(self, skeleton, methods, distortion=None, include_mesh=False, stereo_hand_pixels=128):
        self.hand = HandModel(skeleton)
        self.matchers = {method: StereoMatcher(method) for method in methods}
        self.distortion = distortion
        self.include_mesh = include_mesh
        self.stereo_hand_pixels = stereo_hand_pixels
        self.rect = None
        self.rect_key = None
        self.workspace = WorkspaceCalibration()
        self.pose_filter = HandPoseFilter()
        self.reset()

    def reset(self):
        self.pose_filter.reset()
        self.last_stereo_pose = None
        self.last_pts = None
        self.rig = None
        self.workspace.reset_stream()

    def process(self, meta, planes, preview=False):
        return self.finish(self.observe(self.prepare(meta, planes)), preview)

    def prepare(self, meta, planes, *, defer_detection=False):
        start = perf_counter()
        cameras = meta['cameras']
        if cameras.count(WIDE) != 1:
            raise ValueError(f'Expected one physical wide camera, received {cameras!r}')
        wide = cameras.index(WIDE)
        wide_distortion = self.distortion[wide] if self.distortion else None
        detect_first = (self.hand.kind == 'wilor' and self.hand.cpu_detector is not None
                        and not np.any(wide_distortion))
        native = detect_first and tuple(self.matchers) == ('classical',)
        images = nv12_views(meta, planes) if native else rgb_views(meta, planes)
        result = dict(sequence=meta['sequence'], pts=[v['pts'] for v in meta['views']],
                      frame='native_wide_camera', units='mm', wide_index=wide,
                      skeleton=self.hand.name, calibration='measured_distortion' if self.distortion
                      else 'factory_intrinsics_extrinsics', methods={})
        timing = result['timing_ms'] = {'rgb': elapsed(start)}
        for field in ('encodeMs', 'decodeMs', 'captureToPacketMs', 'captureToPairMs', 'senderQueueMs',
                      'recorded_capture_to_pair_ready_ms'):
            if field in meta:
                timing[field] = meta[field]
        t = perf_counter()
        detection = ...
        if detect_first and not defer_detection:
            detection = self.hand.detect_right(images[wide])
            timing['hand_detection'] = elapsed(t)
        return PreparedFrame(start, meta, images, result, wide_distortion, detection)

    def observe(self, prepared, articulation=None):
        t = perf_counter()
        result = prepared.result
        wide = result['wide_index']
        intrinsic = np.asarray(prepared.meta['views'][wide]['K'], dtype=np.float64)
        hand = self.hand.estimate(prepared.images[wide], intrinsic, prepared.distortion,
                                  detection=prepared.detection, articulation=articulation)
        timing = result['timing_ms']
        timing['skeleton'] = round(timing.get('hand_detection', 0.) + elapsed(t), 2)
        result['detection_score'] = float(hand['score']) if hand is not None else None
        return prepared, hand

    def match_detection(self, prepared):
        """Compute dense stereo while WiLoR reconstructs this same image's fingers."""
        import cv2
        images = prepared.images
        wide = prepared.result['wide_index']
        box, pixels, _ = prepared.detection
        if not np.isfinite(box).all() or not np.isfinite(pixels).all():
            return None
        t = perf_counter()
        rect = Rectification(prepared.meta, wide, self.distortion)
        center, side = box[:2], box[2] / 2.5
        corners = center + side * np.array([[-.5, -.5], [-.5, .5], [.5, -.5], [.5, .5]])
        region = rect.search_region((images[wide].y, images[1-wide].y),
                                    rect.points(np.vstack((pixels, corners))), self.stereo_hand_pixels)
        if region is None:
            return None
        # Use this frame's observed fingers to seed the disparity search band.
        # Actual 3D correspondences are selected later by the skinned mesh.
        xy = np.rint(region.rig.points(pixels) - region.origin).astype(np.int32)
        mask = np.zeros(region.left.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(xy[[0, 1, 5, 9, 13, 17]]), 1)
        thickness = max(2, round(.07 * np.ptp(xy, axis=0).max()))
        for finger in (1, 5, 9, 13, 17):
            cv2.polylines(mask, [xy[[0, finger, finger+1, finger+2, finger+3]]],
                          False, 1, thickness)
        mask = mask.view(bool) & region.valid_left
        if not mask.any():
            return None
        rectify_ms = elapsed(t)
        t = perf_counter()
        raw = self.matchers['classical'].compute(region.left, region.right, region.left.shape[1]-1, mask=mask)
        return MatchedRegion(rect, region, raw, rectify_ms, elapsed(t))

    def finish(self, observation, preview=False, stereo_field=None):
        prepared, hand = observation
        meta, images, result = prepared.meta, prepared.images, prepared.result
        start, wide_distortion = prepared.start, prepared.distortion
        timing = result['timing_ms']
        cameras = meta['cameras']
        wide = result['wide_index']
        view = meta['views'][wide]
        pts = view['pts'][0] / view['pts'][1]
        rig = (meta.get('model'), tuple(cameras), meta['T_1_from_0_mm'])
        if self.rig is not None and (self.rig != rig or pts < self.last_pts):
            self.workspace.reset_stream()
        if self.rig != rig or self.last_pts is None or not 0 < pts - self.last_pts < 0.5:
            self.pose_filter.reset()
            self.last_stereo_pose = None
        self.rig, self.last_pts = rig, pts
        prior = stereo_field.result() if stereo_field is not None else None
        t = perf_counter()
        crop = None
        if hand is not None:
            if prior is not None:
                rect, region = prior.rectification, prior.region
            else:
                key = (rig, wide, [(v['width'], v['height'], v['K']) for v in meta['views']])
                if key != self.rect_key:
                    self.rect = Rectification(meta, wide, self.distortion)
                    self.rect_key = key
                rect, region = self.rect, None
            stereo_images = [im.y if isinstance(im, NV12View) else im for im in images]
            crop = rect.prepare(stereo_images[wide], stereo_images[1-wide], hand, self.stereo_hand_pixels, region)
        timing['rectify_crop'] = round(elapsed(t) + (prior.rectification_ms if prior else 0.), 2)
        if crop is not None:
            result['rectified_scale'] = float(crop.rig.scale)
            result['crop_rectified_xywh'] = [*map(int, crop.origin), crop.left.shape[1],
                                              crop.left.shape[0]]
        panels = {}
        for name, matcher in self.matchers.items():
            if crop is None:
                fit = {'valid': False, 'reason': 'no_right_hand' if hand is None else 'no_stereo_crop'}
            else:
                t = perf_counter()
                if prior is not None and crop.left is prior.region.left:
                    raw, match_ms = prior.disparity, prior.disparity_ms
                else:
                    raw = matcher.compute(crop.left, crop.right, crop.max_disp, mask=crop.mask)
                    match_ms = round(elapsed(t) + (prior.disparity_ms if prior else 0.), 2)
                t = perf_counter()
                disparity, quality = filter_hand_disparity(crop, raw)
                filter_ms = elapsed(t)
                t = perf_counter()
                fit = fit_pose(crop, disparity)
                fit['disparity_quality'] = quality
                fit['timing_ms'] = {'disparity': match_ms, 'filter': filter_ms, 'registration': elapsed(t)}
                if preview:
                    panels[name] = disparity
            if fit['valid'] and self.include_mesh:
                fit['vertices_mm'] = registered_vertices_mm(hand, fit).tolist()
                result.setdefault('faces', np.asarray(hand['faces']).tolist())
            fit['backend'] = matcher.name
            result['methods'][name] = fit
        # Retain only a measured rigid placement through empty clouds for the same
        # continuously detected hand. The current fingers always come from this frame.
        fits = result['methods']
        available = [name for name in fits if fits[name]['valid']]
        if available:
            rank = {'weak': 0, 'model_dependent': 1, 'supported': 2}
            method = max(available, key=lambda name: rank[fits[name]['confidence']['position']])
            result['placement_method'] = method
        self.workspace.update(meta, result, wide_distortion, pts)
        if available:
            fit = fits[method]
            self.last_stereo_pose = {'palm_mm': fit['palm_mm'], 'orientation': fit['orientation'],
                                     'sequence': result['sequence']}
            if 'workspace' in fit:
                self.last_stereo_pose['workspace'] = {k: fit['workspace'][k] for k in ('palm_mm', 'orientation')}
        elif hand is None:
            self.last_stereo_pose = None
        elif self.last_stereo_pose is not None:
            result['held_stereo_pose'] = self.last_stereo_pose
        hand = self.pose_filter.apply(result, hand, self.hand, pts, self.include_mesh)
        end = perf_counter()
        timing['tracking_total'] = round((end - start) * 1000, 2)
        if 'host_timing_ms' in meta:
            result['host_timing_ms'] = {**meta['host_timing_ms'], 'track_start': start * 1000,
                                        'track_end': end * 1000}
        display = (images[wide], hand, crop, panels, view['K'], wide_distortion)
        return result, display


def prefetched(source):
    """Prepare at most one camera pair ahead of the active GPU inference."""
    end = object()
    with ThreadPoolExecutor(1, initializer=prioritize_video_thread) as reader:
        incoming = reader.submit(next, source, end)
        while (item := incoming.result()) is not end:
            incoming = reader.submit(next, source, end)
            yield item


def crop_key(box):
    """Choose the same WiLoR crop from this frame regardless of its predecessor."""
    x, y, side = box
    side = 2 ** (round(math.log2(side) * 16) / 16)
    step = 2 ** math.floor(math.log2(side / 32))
    return round(x / step) * step, round(y / step) * step, side


def current_frame_pipeline(tracker, frames, pool, match, finish, reset, limit):
    """Overlap current-frame articulation with detection and verify its exact crop before use."""
    last_key = None
    count = 0
    pending = None
    from hand_model import requires_full_hand
    with ThreadPoolExecutor(1, initializer=prioritize_video_thread) as gpu:
        for meta, planes in frames:
            if meta is None:
                if pending:
                    pending.result()
                    pending = None
                last_key = None
                reset()
                continue
            prepared = tracker.prepare(meta, planes, defer_detection=True)
            wide = prepared.images[prepared.result['wide_index']]
            guessed = gpu.submit(tracker.hand.regressor, wide, last_key) if last_key is not None else None
            t = perf_counter()
            detection = prepared.detection = tracker.hand.detect_right(wide)
            timing = prepared.result['timing_ms']
            timing['hand_detection'] = elapsed(t)
            full = detection is not None and requires_full_hand(wide, detection)
            key = None
            field = None
            if detection is not None:
                key = tuple(map(float, detection[0])) if full else crop_key(detection[0])
                field = match.submit(tracker.match_detection, prepared)
            t = perf_counter()
            articulation = None
            if guessed is not None:
                candidate = guessed.result()
                if last_key == key and not full:
                    articulation = candidate
            if key is not None and articulation is None:
                articulation = tracker.hand.regressor(wide, key, full=full)
            prepared.result['crop_speculation_hit'] = key is not None and last_key == key and not full
            prepared.result['full_hand_grid'] = bool(full)
            last_key = None if full else key
            observation = tracker.observe(prepared, articulation)
            timing['skeleton'] = elapsed(prepared.start)
            timing['articulation_after_detection'] = elapsed(t)
            if pending:
                pending.result()
            pending = pool.submit(finish, observation, field)
            count += 1
            if count == limit:
                break
        if pending:
            pending.result()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--live', action='store_true')
    mode.add_argument('--replay', type=Path, metavar='RECORDING')
    p.add_argument('--viewer-url', default='http://127.0.0.1:8766')
    p.add_argument('--serial', help='Use the direct USB receiver for this phone')
    p.add_argument('--skeleton', choices=('auto','fah-l','fah-h','wilor'), default='auto')
    p.add_argument('--stereo', choices=('classical','neural','both'), default='classical')
    p.add_argument('--stereo-hand-pixels', type=int, help='Longest hand dimension on the rectified grid '
                   '(default: 128 for classical, native for neural/both; 0 always uses native sampling)')
    p.add_argument('--distortion', type=Path, help='JSON containing two OpenCV coefficient lists in stream order')
    p.add_argument('--exact-hand-crop', action='store_true', help='Use the continuous detector crop for WiLoR')
    p.add_argument('--mesh', action='store_true', help='Include registered vertices and triangle indices in JSON')
    p.add_argument('--output', type=Path, help='Write per-pair JSONL to a new file (default stdout)')
    p.add_argument('--preview-port', type=int, help='Publish a loopback tracking preview and latest pose JSON')
    p.add_argument('--limit', type=int, help='Stop after this many complete pairs')
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error('Expected a positive frame limit')
    if args.stereo_hand_pixels is None:
        args.stereo_hand_pixels = 128 if args.stereo == 'classical' else 0
    if args.stereo_hand_pixels < 0:
        p.error('Expected a nonnegative stereo hand size')
    return args


def main():
    args = parse_args()
    import cv2
    cv2.setNumThreads(1)
    distortion = json.loads(args.distortion.read_text()) if args.distortion else None
    if distortion is not None and (not isinstance(distortion, list) or len(distortion) != 2):
        raise ValueError('Expected distortion for both cameras in wire order')
    methods = ['classical', 'neural'] if args.stereo == 'both' else [args.stereo]
    # Third-party weight loaders print progress; keep stdout valid JSON Lines.
    with contextlib.redirect_stdout(sys.stderr):
        tracker = Tracker(args.skeleton, methods, distortion, args.mesh, args.stereo_hand_pixels)
    stop = Event()
    frames = live(args.viewer_url.rstrip('/'), args.serial, stop) if args.live else replay(args.replay)
    with contextlib.ExitStack() as stack:
        stack.callback(frames.close)
        for matcher in tracker.matchers.values():
            if matcher.method == 'classical':
                stack.callback(matcher.reverse.shutdown)
        if tracker.hand.kind == 'wilor' and tracker.hand.cpu_detector is not None:
            stack.callback(tracker.hand.cpu_detector.close)
            stack.callback(tracker.hand.regressor.close)
        output = stack.enter_context(args.output.open('x')) if args.output else sys.stdout
        preview = None
        if args.preview_port is not None:
            from track_preview import Preview
            preview = stack.enter_context(Preview(args.preview_port, tracker.workspace, tracker.pose_filter.settings))
        def publish(observation, field):
            result, display = tracker.finish(observation, preview is not None, field)
            line = json.dumps(result, separators=(',', ':'), allow_nan=False)
            print(line, file=output, flush=True)
            if preview:
                preview.update(result, line, *display)

        # Each processor owns its model/state. Start the next detection while
        # the GPU articulates this frame and the CPU publishes the preceding fit.
        # One slot between stages bounds memory and preserves capture order.
        prioritize_video_thread()
        stereo = stack.enter_context(ThreadPoolExecutor(1, initializer=prioritize_video_thread))
        match = stack.enter_context(ThreadPoolExecutor(1, initializer=prioritize_video_thread))
        if (not args.exact_hand_crop and tracker.hand.kind == 'wilor' and tracker.hand.cpu_detector
                and methods == ['classical'] and args.stereo_hand_pixels and distortion is None):
            def reset():
                tracker.reset()
                if preview:
                    preview.clear()
            stack.callback(stop.set)
            current_frame_pipeline(tracker, frames, stereo, match, publish, reset, args.limit)
            return

        def inputs():
            count = 0
            for meta, planes in frames:
                if meta is None:
                    yield None
                    continue
                yield tracker.prepare(meta, planes)
                count += 1
                if count == args.limit:
                    return

        prepared_frames = prefetched(inputs())
        stack.callback(prepared_frames.close)
        stack.callback(stop.set)
        pending = None
        for prepared in prepared_frames:
            field = None
            if (prepared is not None and isinstance(prepared.detection, tuple)
                    and isinstance(prepared.images[0], NV12View) and tracker.stereo_hand_pixels):
                field = match.submit(tracker.match_detection, prepared)
            observation = tracker.observe(prepared) if prepared is not None else None
            if pending is not None:
                pending.result()
                pending = None
            if observation is None:
                tracker.reset()
                if preview:
                    preview.clear()
            else:
                pending = stereo.submit(publish, observation, field)
        if pending is not None:
            pending.result()


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        main()
    except KeyboardInterrupt:
        pass
