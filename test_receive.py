import json
import socket
import struct
import unittest

from receive import read_pair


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
