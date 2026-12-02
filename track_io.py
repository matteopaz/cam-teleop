"""Read the same calibrated stereo packets from disk, the viewer, or USB."""
import json
import sys
import threading
from urllib.error import URLError
from urllib.request import Request, urlopen

import av
import numpy as np

from receive import read_pair
from viewer import LatestPair, StereoDecoder, receive


class Reader:
    """Expose readinto with the interface used by the USB packet parser."""
    def __init__(self, stream):
        self.recv_into = stream.readinto


def replay(path):
    decoder = None
    last_sequence = None
    try:
        with open(path, 'rb') as stream:
            reader = Reader(stream)
            while stream.peek(1):
                meta, _, parts = read_pair(reader)
                # Preserve measured durations, never clock anchors from an earlier session.
                clock = meta.pop('host_timing_ms', {})
                if 'capture' in clock and 'pair_ready' in clock:
                    meta['recorded_capture_to_pair_ready_ms'] = clock['pair_ready'] - clock['capture']
                sequence = meta['sequence']
                if last_sequence is not None and sequence <= last_sequence and decoder:
                    decoder.close()
                    decoder = None
                last_sequence = sequence
                if 'codec' in meta:
                    if decoder is None:
                        decoder = StereoDecoder()
                    _, parts = decoder.unpack(meta, parts)
                yield meta, parts
    finally:
        if decoder is not None:
            decoder.close()


def viewer_frames(url, stop=None):
    version = '0'
    while stop is None or not stop.is_set():
        request = Request(f'{url}/pair?{version}', headers={'X-Fresh-Pair': '1'})
        with urlopen(request, timeout=15) as response:
            next_version = response.headers['X-Pair-Version']
            if response.status == 204:
                if next_version != version:
                    yield None, ()
            else:
                meta, _, parts = read_pair(Reader(response))
                yield meta, parts
            version = next_version


def live(url, serial, stop=None):
    stop = stop if stop is not None else threading.Event()
    if not serial:
        try:
            with urlopen(url + '/', timeout=1):
                pass
        except (URLError, TimeoutError):
            pass
        else:
            print(f'Using viewer at {url}', file=sys.stderr)
            while not stop.is_set():
                try:
                    yield from viewer_frames(url, stop)
                except (URLError, OSError, EOFError):
                    yield None, ()
                    stop.wait(1)
            return

    print('Using USB receiver', file=sys.stderr)
    bus = LatestPair()
    threading.Thread(target=receive, args=(bus, serial, stop), daemon=True).start()
    version = 0
    try:
        while not stop.is_set():
            next_version, packet = bus.after(version, timeout=.5, fresh=True)
            if version == next_version:
                continue
            version = next_version
            if packet:
                _, header, *parts = packet
                yield json.loads(header), parts
            else:
                yield None, ()
    finally:
        stop.set()


class NV12View:
    """Active image planes directly backed by one decoded stereo packet."""
    def __init__(self, y, uv, fmt):
        self.y, self.uv, self.fmt = y, uv, fmt
        self.shape = (*y.shape, 3)

    def rgb(self):
        return self._color(self.y, self.uv, 'rgb24')

    def preview_bgr(self, size):
        """Convert only the pixels needed by the camera monitor."""
        import cv2
        width, height = size
        if width % 2 or height % 2:
            return cv2.resize(self._color(self.y, self.uv, 'bgr24'), size)
        if self.y.shape == (height, width):
            return self._color(self.y, self.uv, 'bgr24')
        y = cv2.resize(self.y, size)
        uv = cv2.resize(self.uv, (width // 2, height // 2))
        return self._color(y, uv, 'bgr24')

    def _color(self, y, uv, pixel_format):
        packed = np.concatenate((y, uv.reshape(y.shape[0] // 2, -1)), axis=0)
        frame = av.VideoFrame.from_numpy_buffer(packed, format='nv12')
        source_range = {0x34323066: 'JPEG', 0x34323076: 'MPEG'}[self.fmt]
        return av.video.reformatter.VideoReformatter().reformat(
            frame, format=pixel_format, src_colorspace='ITU709', src_color_range=source_range,
            dst_color_range='JPEG').to_ndarray()


def sample_rgb(image, matrix, dest, pad=None):
    """Sample the two small network inputs directly from calibrated BT.709 NV12."""
    import cv2
    h, w = dest.shape[:2]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    border = cv2.BORDER_REPLICATE if pad is None else cv2.BORDER_CONSTANT
    if not isinstance(image, NV12View):
        return cv2.warpAffine(image, matrix, (w, h), dst=dest, flags=flags, borderMode=border,
                              borderValue=(pad or 0,) * 3)
    limited = image.fmt == 0x34323076
    gain, chroma, black = (255 / 219, 255 / 224, 16) if limited else (1., 1., 0)
    y = cv2.warpAffine(image.y, matrix, (w, h), flags=flags, borderMode=border,
                       borderValue=black + (pad or 0) / gain)
    chroma_map = matrix * .5
    chroma_map[:, 2] -= .25
    uv = cv2.warpAffine(image.uv, chroma_map, (w, h), flags=flags, borderMode=border,
                        borderValue=(128, 128))
    # Each row converts Y, Cb, Cr to one RGB channel, including range offsets.
    transform = np.float32([[gain, 0, 1.5748 * chroma], [gain, -.187324 * chroma, -.468124 * chroma],
                            [gain, 1.8556 * chroma, 0]])
    offset = -(transform @ np.float32([black, 128, 128]))
    return cv2.transform(cv2.merge((y, uv)), np.column_stack((transform, offset)), dst=dest)


def nv12_views(meta, parts):
    images = []
    for index, view in enumerate(meta['views']):
        w, h = view['width'], view['height']
        if w % 2 or h % 2 or view['format'] not in (0x34323066, 0x34323076):
            raise ValueError('Expected even-sized NV12 images')
        planes = []
        for p, height in enumerate((h, h // 2)):
            stride, rows = view['strides'][p], view['planeRows'][p]
            if stride < w or rows < height:
                raise ValueError('Invalid active NV12 dimensions')
            plane = np.frombuffer(parts[2 * index + p], np.uint8).reshape(rows, stride)
            planes.append(plane[:height, :w])
        images.append(NV12View(planes[0], planes[1].reshape(h // 2, w // 2, 2), view['format']))
    return images


def rgb_views(meta, parts):
    return [image.rgb() for image in nv12_views(meta, parts)]
