import json
from pathlib import Path
import struct
import tempfile
import unittest

import av
import cv2
import numpy as np

from track_io import nv12_views, replay, rgb_views, sample_rgb


def packet(header, parts):
    raw = json.dumps(header).encode()
    return struct.pack('>I', len(raw)) + raw + b''.join(parts)


class TrackingInputTests(unittest.TestCase):
    def test_replay_stride_range_and_truncation(self):
        view = dict(width=8, height=8, strides=[12, 12], planeRows=[9, 4], format=0x34323066)
        head = dict(sequence=9, views=[view, view], host_timing_ms={"capture": 123., "pair_ready": 200.})
        luma = np.full((9, 12), 255, np.uint8)
        luma[:8, :8] = 64
        parts = [luma.tobytes(), bytes([128]) * 48] * 2
        first = packet(head, parts)
        with tempfile.TemporaryDirectory() as path:
            p = Path(path) / 'raw.stereo'
            p.write_bytes(first + first[:-1])
            with self.assertRaises(EOFError):
                for meta, buffers in replay(p):
                    self.assertNotIn("host_timing_ms", meta)
                    self.assertEqual(meta['recorded_capture_to_pair_ready_ms'], 77.)
                    eyes = rgb_views(meta, buffers)
                    self.assertEqual(eyes[1].shape, (8, 8, 3))
                    np.testing.assert_allclose(eyes[0], 64, atol=2)

    def test_network_crops_preserve_both_nv12_ranges_and_padding(self):
        for fmt in (0x34323066, 0x34323076):
            view = dict(width=16, height=12, strides=[20, 20], planeRows=[14, 6], format=fmt)
            y = np.full((14, 20), 220, np.uint8)
            y[:12, :16] = 110
            uv = np.tile(np.uint8([150, 170]), (6, 10))
            src = nv12_views({'views': [view, view]}, [y, uv] * 2)[0]
            dest = np.empty((8, 8, 3), np.uint8)
            sample_rgb(src, np.float32([[1, 0, 4], [0, 1, 2]]), dest)
            np.testing.assert_allclose(dest, src.rgb()[2:10, 4:12], atol=2)
            self.assertTrue(np.shares_memory(src.y, y))

    def test_monitor_resize_preserves_color_order_and_range(self):
        for fmt in (0x34323066, 0x34323076):
            view = dict(width=32, height=24, strides=[40, 40], planeRows=[24, 12], format=fmt)
            y = np.tile(np.arange(40, dtype=np.uint8) * 3 + 45, (24, 1))
            uv = np.tile(np.uint8([150, 170]), (12, 20))
            src = nv12_views({'views': [view, view]}, [y, uv] * 2)[0]
            for size in ((16, 12), (15, 11), (32, 24)):
                with self.subTest(fmt=fmt, size=size):
                    expected = cv2.resize(src.rgb()[:, :, ::-1], size)
                    np.testing.assert_allclose(src.preview_bgr(size), expected, atol=2)

    def test_recorded_h264_reference_frames(self):
        w, h = 128, 96
        enc = av.CodecContext.create('libx264','w')
        enc.width, enc.height, enc.pix_fmt = w, h, 'yuv420p'
        from fractions import Fraction
        enc.time_base = Fraction(1, 30)
        enc.options = {'preset':'ultrafast', 'tune':'zerolatency', 'bf':'0'}
        recording = bytearray()
        for i in range(3):
            frame = av.VideoFrame.from_ndarray(np.full((h,w,3), 75+10*i, np.uint8),format='rgb24')
            unit = bytes(enc.encode(frame)[0])
            view = dict(width=w, height=h, format=0x34323076)
            head = dict(sequence=10+i,views=[view,view],codec='h264-annexb',encodedBytes=[len(unit)]*2)
            recording.extend(packet(head, [unit,unit]))
        with tempfile.TemporaryDirectory() as path:
            p = Path(path) / 'h264.stereo'
            p.write_bytes(recording)
            for i,(meta, parts) in enumerate(replay(p)):
                left,right = rgb_views(meta, parts)
                np.testing.assert_array_equal(left, right)
                self.assertAlmostEqual(float(left.mean()), 75+10*i, delta=4)
            self.assertEqual(i,2)
