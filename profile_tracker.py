"""Measure fresh stereo publications at the playground server boundary."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import struct
import threading
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np


def percentiles(values):
    if not len(values):
        return None
    p50, p95 = np.percentile(values, (50, 95))
    return {'p50': round(float(p50), 2), 'p95': round(float(p95), 2)}


def profile(url, seconds):
    etag = ''
    rows = []
    interruptions = 0
    start = perf_counter()
    while perf_counter() - start < seconds:
        req = Request(url.rstrip('/') + '/playground/pose?profile', headers={'If-None-Match': etag})
        try:
            with urlopen(req, timeout=5) as response:
                packet = json.loads(response.read())
                received = perf_counter() * 1000
                etag = response.headers['ETag']
        except HTTPError as error:
            if error.code == 304:
                continue
            raise
        except (TimeoutError, URLError, ConnectionError):
            interruptions += 1
            sleep(.05)
            continue
        if 'profile' not in packet:
            continue
        row = dict(sequence=packet['sequence'], status=packet['status'], placement=packet.get('placement'),
                   received=received, **packet['profile'])
        # A long poll may initially return a previously published result.
        if row['host']['published'] >= start * 1000:
            rows.append(row)
    duration = perf_counter() - start
    fresh = [r for r in rows if r['placement'] in ('stereo', 'weak_stereo')]
    summary = dict(duration_s=round(duration, 3), updates=len(rows), interrupted_requests=interruptions,
                   placements=dict(Counter(r['placement'] or r['status'] for r in rows)),
                   fresh_fits=len(fresh), fresh_fits_hz=round(len(fresh) / duration, 2),
                   interval_ms=percentiles(np.diff([r['host']['published'] for r in fresh])))
    for key in ('capture', 'header', 'pair_ready', 'track_start'):
        summary[key + '_to_published_ms'] = percentiles(
            [r['host']['published'] - r['host'][key] for r in fresh if key in r['host']])
    summary['published_to_http_read_ms'] = percentiles([r['received'] - r['host']['published'] for r in fresh])
    for key in ('pair_ready', 'capture'):
        summary[key + '_to_http_read_ms'] = percentiles(
            [r['received'] - r['host'][key] for r in fresh if key in r['host']])
    summary['reconstructed_capture_to_http_read_ms'] = percentiles(
        [r['stages']['recorded_capture_to_pair_ready_ms'] + r['received'] - r['host']['pair_ready']
         for r in fresh if 'recorded_capture_to_pair_ready_ms' in r['stages'] and 'pair_ready' in r['host']])
    summary['phone_clock_half_rtt_ms'] = percentiles([r['host']['phone_clock_half_rtt'] for r in fresh
                                                      if 'phone_clock_half_rtt' in r['host']])
    summary['camera_all_updates'] = {
        'capture_to_packet_ms': percentiles([r['stages']['captureToPacketMs'] for r in rows
                                             if 'captureToPacketMs' in r['stages']]),
        'capture_to_pair_ready_ms': percentiles([r['host']['pair_ready'] - r['host']['capture']
                                                 for r in rows if {'pair_ready', 'capture'} <= r['host'].keys()]),
    }
    return {'summary': summary, 'samples': rows}


def serve_recording(path, port):
    """Expose a short clip through the live viewer protocol at the camera's recorded cadence."""
    from http.server import ThreadingHTTPServer
    from track_io import replay
    from viewer import LatestPair, Viewer, prioritize_video_thread

    frames = list(replay(path))
    if not frames:
        raise ValueError('Recording contains no stereo pairs')
    times = [m['views'][0]['pts'][0] / m['views'][0]['pts'][1] for m, _ in frames]
    offsets = np.subtract(times, times[0])
    if (np.diff(offsets) <= 0).any():
        raise ValueError('Use a continuous recording with increasing camera timestamps')
    period = np.median(np.diff(offsets)) if len(frames) > 1 else 1 / frames[0][0]['targetFPS']
    duration = offsets[-1] + period
    sequences_per_loop = frames[-1][0]['sequence'] - frames[0][0]['sequence'] + 1
    with ThreadingHTTPServer(('127.0.0.1', port), Viewer) as server:
        server.latest = LatestPair()
        server.page = b'Recorded stereo input for tracker profiling'
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f'Serving {len(frames)} pairs at their recorded cadence on port {server.server_port}', flush=True)
        prioritize_video_thread()
        start = perf_counter()
        try:
            while True:
                cycle, phase = divmod(perf_counter() - start, duration)
                i = bisect_right(offsets, phase) - 1
                original, planes = frames[i]
                meta = {k: v for k, v in original.items() if k not in (
                    'captureHostS', 'clockReplyHostS', 'captureToPacketMs', 'encodeMs', 'decodeMs')}
                meta['sequence'] += int(cycle) * sequences_per_loop
                meta['views'] = [dict(v, pts=[v['pts'][0] + round(cycle * duration * v['pts'][1]), v['pts'][1]])
                                 for v in original['views']]
                meta['host_timing_ms'] = {'pair_ready': perf_counter() * 1000}
                header = json.dumps(meta, separators=(',', ':')).encode()
                server.latest.publish((struct.pack('>I', len(header)), header, *planes))
                next_offset = offsets[i + 1] if i + 1 < len(frames) else duration
                sleep(max(0., start + cycle * duration + next_offset - perf_counter()))
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--url', default='http://127.0.0.1:8767')
    mode.add_argument('--serve-recording', type=Path, help='Loop a short stereo recording from RAM as a viewer source')
    parser.add_argument('--port', type=int, default=8780, help='Port for the recorded viewer source')
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.serve_recording:
        serve_recording(args.serve_recording, args.port)
        raise SystemExit
    if args.output is None:
        parser.error('Choose a new file for --output')
    if args.seconds <= 0:
        parser.error('Expected a positive duration')
    with args.output.open('x') as output:
        report = profile(args.url, args.seconds)
        json.dump(report, output, separators=(',', ':'), allow_nan=False)
        print(json.dumps(report['summary'], indent=2))
