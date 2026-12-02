"""Run WiLoR on a resident Metal graph independent of the stereo worker's Python lock."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np


def _load(ckpt, means, shared):
    import mlx.core as mx
    from hand_model import _load_wilor
    from viewer import prioritize_video_thread
    global _articulate, _geometry, _image
    prioritize_video_thread()
    _, _articulate, *_geometry = _load_wilor(ckpt, means)
    pixels = np.frombuffer(shared, np.uint8).reshape(256, 256, 3)
    _image = mx.from_dlpack(pixels, copy=False)


def _ready():
    import mlx.core as mx
    mx.eval(_articulate(_image, full=True))
    mx.eval(_articulate(_image, full=False))
    return _geometry


def _run(full):
    import mlx.core as mx
    output = _articulate(_image, full)
    mx.eval(*output)
    return tuple(np.asarray(a) for a in output)


class WiLoRWorker:
    def __init__(self, ckpt, means):
        ctx = multiprocessing.get_context('spawn')
        shared = ctx.RawArray('B', 256 * 256 * 3)
        self.crop = np.frombuffer(shared, np.uint8).reshape(256, 256, 3)
        self.worker = ProcessPoolExecutor(1, mp_context=ctx, initializer=_load,
                                          initargs=(ckpt, means, shared))
        self.geometry = self.worker.submit(_ready).result()

    def __call__(self, rgb, box, full=False):
        from track_io import sample_rgb
        cx, cy, size = box
        step = size / 256.
        matrix = np.float32([[step, 0, cx - size / 2 + step / 2],
                             [0, step, cy - size / 2 + step / 2]])
        sample_rgb(rgb, matrix, self.crop)
        return self.worker.submit(_run, full).result()

    def close(self):
        self.worker.shutdown()
