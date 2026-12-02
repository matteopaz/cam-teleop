"""Receive CamTeleop stereo pairs over Apple's local USB multiplexing daemon."""
import argparse
import contextlib
import json
import plistlib
import socket
import struct
import sys
import time

PORT = 49173


def exact(sock, count):
    data = bytearray(count)
    view = memoryview(data)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise EOFError("USB stream closed")
        view = view[n:]
    return data


def mux(sock, message):
    body = plistlib.dumps(dict(ClientVersionString="cam-teleop", ProgName="cam-teleop",
                               kLibUSBMuxVersion=3, **message))
    sock.sendall(struct.pack("<4I", 16 + len(body), 1, 8, 1) + body)
    size, version, kind, tag = struct.unpack("<4I", exact(sock, 16))
    if (version, kind, tag) != (1, 8, 1) or not 16 < size <= 4000000:
        raise ValueError("Invalid usbmux response")
    return plistlib.loads(exact(sock, size - 16))


@contextlib.contextmanager
def usb(serial=None):
    with socket.socket(socket.AF_UNIX) as listing:
        listing.settimeout(4)
        listing.connect("/var/run/usbmuxd")
        devices = [d for d in mux(listing, {"MessageType": "ListDevices"})["DeviceList"]
                   if d["Properties"]["ConnectionType"] == "USB" and
                   (serial is None or d["Properties"]["SerialNumber"] == serial)]
    if len(devices) != 1:
        raise OSError("Connect one unlocked, trusted iPhone or select --serial")
    with socket.socket(socket.AF_UNIX) as stream:
        stream.settimeout(5)
        stream.connect("/var/run/usbmuxd")
        result = mux(stream, dict(MessageType="Connect", DeviceID=devices[0]["DeviceID"],
                                  PortNumber=socket.htons(PORT)))
        if result.get("Number") != 0:
            raise OSError("Open CamTeleop on the iPhone (USB connect code %s)" % result.get("Number"))
        yield stream


def pair_parts(sock):
    """Read one header, then yield its payloads in wire order. Consume before the next header."""
    size, = struct.unpack(">I", exact(sock, 4))
    if not 0 < size <= 65536:
        raise ValueError("Invalid stereo header size")
    header = exact(sock, size)
    meta = json.loads(header)
    views = meta["views"]
    if len(views) != 2:
        raise ValueError("Expected two views")
    if "codec" in meta:
        sizes = meta.get("encodedBytes")
        if (meta["codec"] != "h264-annexb" or not isinstance(sizes, list) or len(sizes) != 2
                or any(type(n) is not int or not 0 < n <= 32 << 20 for n in sizes)):
            raise ValueError("Invalid encoded stereo packet")
        return meta, header, (exact(sock, n) for n in sizes)
    sizes = []
    for v in views:
        if len(v["strides"]) != 2 or len(v["planeRows"]) != 2:
            raise ValueError("Expected NV12 planes")
        for stride, rows in zip(v["strides"], v["planeRows"]):
            if not (0 < stride <= 32768 and 0 < rows <= 8192 and stride * rows <= 32 << 20):
                raise ValueError("Invalid plane dimensions")
            sizes.append(stride * rows)
    return meta, header, (exact(sock, n) for n in sizes)


def read_pair(sock):
    meta, header, parts = pair_parts(sock)
    return meta, header, list(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial")
    parser.add_argument("--record", help="Save complete pairs using the wire format (new file)")
    parser.add_argument("--once", action="store_true", help="Exit after one pair or connection failure")
    args = parser.parse_args()
    previous = None
    with open(args.record, "xb") if args.record else contextlib.nullcontext() as file:
        while True:
            try:
                with usb(args.serial) as stream:
                    start = time.monotonic()
                    count = 0
                    initial = True
                    while True:
                        meta, header, planes = read_pair(stream)
                        if file:
                            file.write(struct.pack(">I", len(header)))
                            file.write(header)
                            for plane in planes:
                                file.write(plane)
                        if initial:
                            print(json.dumps(meta), flush=True)
                            initial = False
                        previous = None
                        count += 1
                        now = time.monotonic()
                        if now - start >= 1:
                            print(f"{count/(now-start):.1f} received pairs/s", flush=True)
                            start, count = now, 0
                        if args.once:
                            return
            except (OSError, EOFError, ValueError) as exc:
                if file and isinstance(exc, OSError) and exc.errno in (28, 5, 27):
                    raise
                if args.once:
                    sys.exit(str(exc))
                if str(exc) != previous:
                    print(exc, file=sys.stderr)
                    previous = str(exc)
                time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
