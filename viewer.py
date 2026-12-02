"""Loopback HTTP viewer for synchronized CamTeleop frames."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import struct
import sys
import threading
from urllib.parse import urlsplit

from receive import pair_parts, usb


class EventRate:
    """Count events in the preceding second, after a full observation window."""
    def __init__(self):
        self.events = deque()
        self.start = None

    def observe(self, now, event=True):
        if self.start is None:
            self.start = now
        while self.events and self.events[0] <= now - 1:
            self.events.popleft()
        if event:
            self.events.append(now)
        return len(self.events) if now - self.start >= 1 else None


class LatestPair:
    def __init__(self):
        self.condition = threading.Condition()
        self.version = 0
        self.published = 0.
        self.packet = ()

    def publish(self, packet):
        with self.condition:
            self.version += 1
            self.published = time.perf_counter()
            self.packet = packet
            self.condition.notify_all()

    def after(self, version, timeout=10, fresh=False):
        with self.condition:
            self.condition.wait_for(lambda: self.version != version, timeout=timeout)
            # A real-time tracker can choose the next exposure when this pair is
            # already aging. Bound the additional wait for slow or stopped sources.
            if fresh and self.packet and self.version != version and time.perf_counter() - self.published > .003:
                current = self.version
                self.condition.wait_for(lambda: self.version != current, timeout=.018)
            return self.version, self.packet


def prioritize_video_thread():
    # Darwin user-interactive QoS applies only to this live video thread.
    if sys.platform == "darwin":
        import ctypes
        qos_class_user_interactive = 0x21  # sys/qos.h
        ctypes.CDLL(None).pthread_set_qos_class_self_np(qos_class_user_interactive, 0)


class StereoDecoder:
    """Decode in wire order before publishing to a latest-only consumer."""
    def __init__(self):
        import av
        from av.codec.hwaccel import HWAccel
        self.av = av
        self.decoders = [av.CodecContext.create("h264", "r", hwaccel=HWAccel("videotoolbox"))
                         for _ in range(2)]
        for decoder in self.decoders:
            decoder.thread_count = 1

        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decode-wide",
                                         initializer=prioritize_video_thread)

    def close(self):
        self.worker.shutdown(wait=True)

    def decode_eye(self, index, view, unit, sequence):
        packet = self.av.Packet(unit)
        packet.pts = packet.dts = sequence
        frames = self.decoders[index].decode(packet)
        if len(frames) != 1 or frames[0].pts != sequence:
            raise ValueError("Decoder did not return the current stereo frame")
        frame = frames[0]
        if (frame.width, frame.height) != (view["width"], view["height"]):
            raise ValueError("Decoded dimensions disagree with camera calibration")
        frame = frame.reformat(format="nv12")
        view["strides"] = [plane.line_size for plane in frame.planes]
        view["planeRows"] = [plane.height for plane in frame.planes]
        return [memoryview(plane)[:plane.line_size * plane.height] for plane in frame.planes]

    def unpack(self, meta, units):
        units = iter(units)
        wide_unit = next(units)
        start = time.perf_counter()
        wide, secondary = meta["views"]
        sequence = meta["sequence"]
        wide_planes = self.worker.submit(self.decode_eye, 0, wide, wide_unit, sequence)
        secondary_planes = self.decode_eye(1, secondary, next(units), sequence)
        planes = wide_planes.result() + secondary_planes
        meta["transportCodec"] = meta.pop("codec")
        meta.pop("encodedBytes")
        meta["decodeMs"] = (time.perf_counter() - start) * 1000
        return json.dumps(meta, separators=(",", ":")).encode(), planes


class CaptureClock:
    """Bracket phone-to-Mac clock offset using a probe echoed in a frame header."""
    def __init__(self):
        self.pending = None
        self.last_probe = -1.
        self.samples = deque()

    def probe(self, stream):
        now = time.perf_counter()
        if self.pending is None and now - self.last_probe >= .08:
            self.pending = self.last_probe = now
            stream.sendall(b'T')

    def header(self, meta, received):
        reply = meta.get('clockReplyHostS')
        if reply is not None and self.pending is not None:
            half = (received - self.pending) / 2
            offset = self.pending + half - reply
            self.samples.append((received, half, offset))
            self.pending = None
        while self.samples and received - self.samples[0][0] > 5:
            self.samples.popleft()
        timing = {'header': received * 1000}
        if self.samples and 'captureHostS' in meta:
            _, half, offset = min(self.samples, key=lambda sample: sample[1])
            timing['capture'] = (meta['captureHostS'] + offset) * 1000
            timing['phone_clock_half_rtt'] = half * 1000
        return timing


def receive(latest, serial, stop):
    prioritize_video_thread()
    last_error = None
    while not stop.is_set():
        decoder = None
        try:
            with usb(serial) as stream:
                clock = CaptureClock()
                arrivals = EventRate()
                while not stop.is_set():
                    clock.probe(stream)
                    meta, _, planes = pair_parts(stream)
                    timing = clock.header(meta, time.perf_counter())
                    if "codec" in meta:
                        if decoder is None:
                            decoder = StereoDecoder()
                        _, planes = decoder.unpack(meta, planes)
                    else:
                        planes = list(planes)
                    ready = time.perf_counter()
                    meta['incoming_camera_fps'] = arrivals.observe(ready)
                    timing['pair_ready'] = ready * 1000
                    meta['host_timing_ms'] = timing
                    header = json.dumps(meta, separators=(',', ':')).encode()
                    latest.publish((struct.pack(">I", len(header)), header, *planes))
                    last_error = None
        except (OSError, EOFError, ValueError) as error:
            if str(error) != last_error:
                print(error, file=sys.stderr, flush=True)
                last_error = str(error)
            if latest.packet:
                latest.publish(())
            stop.wait(1)
        finally:
            if decoder is not None:
                decoder.close()


class Viewer(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/":
            self.reply(200, "text/html; charset=utf-8", (self.server.page,))
        elif url.path == "/pair" and url.query.isascii() and url.query.isdecimal() and len(url.query) < 20:
            version, packet = self.server.latest.after(int(url.query), fresh=self.headers.get("X-Fresh-Pair") == "1")
            self.reply(200 if packet and str(version) != url.query else 204,
                       "application/octet-stream", packet if str(version) != url.query else (),
                       version)
        else:
            self.send_error(404)

    def reply(self, status, content_type, parts, version=None):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(sum(map(len, parts))))
            if version is not None:
                self.send_header("X-Pair-Version", str(version))
            self.end_headers()
            for part in parts:
                self.wfile.write(part)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Viewer) as server:
        server.page = Path(__file__).with_name("viewer.html").read_bytes()
        server.latest = LatestPair()
        stop = threading.Event()
        threading.Thread(target=receive, args=(server.latest, args.serial, stop), daemon=True).start()
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()


if __name__ == "__main__":
    main()
