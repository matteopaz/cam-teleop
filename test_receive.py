import json
import socket
import struct
import unittest
from unittest.mock import Mock, patch

from receive import pair_parts, read_pair
from viewer import CaptureClock


class ReceiverTest(unittest.TestCase):
    def test_pair_boundaries_and_unplug(self):
        view = {"strides": [8, 8], "planeRows": [4, 2]}
        head = json.dumps({"views": [view, view]}).encode()
        wire = struct.pack(">I", len(head)) + head + bytes(range(96))
        a, b = socket.socketpair()
        with a, b:
            a.sendall(wire + wire + wire[:-1])
            a.shutdown(socket.SHUT_WR)
            for _ in range(2):
                _, _, planes = read_pair(b)
                self.assertEqual([len(p) for p in planes], [32, 16, 32, 16])
                self.assertEqual(b"".join(planes), bytes(range(96)))
            with self.assertRaises(EOFError):
                read_pair(b)

    def test_compressed_stereo_packet_and_truncation(self):
        meta = {"views": [{}, {}], "codec": "h264-annexb", "encodedBytes": [4, 5]}
        header = json.dumps(meta).encode()
        wire = struct.pack(">I", len(header)) + header + b"leftright"
        a, b = socket.socketpair()
        with a, b:
            a.sendall(wire + wire[:-1])
            a.shutdown(socket.SHUT_WR)
            self.assertEqual(read_pair(b), (meta, header, [b"left", b"right"]))
            with self.assertRaises(EOFError):
                read_pair(b)

    def test_first_eye_can_decode_while_second_is_in_transit(self):
        meta = {"views": [{}, {}], "codec": "h264-annexb", "encodedBytes": [4, 5]}
        header = json.dumps(meta).encode()
        a, b = socket.socketpair()
        with a, b:
            b.settimeout(1)
            a.sendall(struct.pack(">I", len(header)) + header + b"left")
            _, _, parts = pair_parts(b)
            self.assertEqual(next(parts), b"left")
            a.sendall(b"right")
            self.assertEqual(list(parts), [b"right"])

    def test_clock_uses_recent_bracket_and_never_invents_a_capture_timestamp(self):
        clock = CaptureClock()
        stream = Mock()
        with patch('viewer.time.perf_counter', return_value=100.):
            clock.probe(stream)
            clock.probe(stream)
        stream.sendall.assert_called_once_with(b'T')
        self.assertNotIn('capture', clock.header({'captureHostS': 2.9}, 100.001))
        first = clock.header({'clockReplyHostS': 3., 'captureHostS': 2.95}, 100.004)
        self.assertAlmostEqual(first['capture'], 99952.)
        self.assertAlmostEqual(first['phone_clock_half_rtt'], 2.)
        with patch('viewer.time.perf_counter', return_value=101.):
            clock.probe(stream)
        later = clock.header({'clockReplyHostS': 4., 'captureHostS': 3.95}, 101.020)
        self.assertAlmostEqual(later['phone_clock_half_rtt'], 2.)
        self.assertNotIn('capture', clock.header({'captureHostS': 9.}, 107.))
