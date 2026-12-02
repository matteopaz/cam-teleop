"""WiLoR's original YOLO pose detector on the Mac Neural Engine."""
import os
from pathlib import Path
import tempfile

from numba import njit
import numpy as np


WEIGHTS = "pretrained_models/detector.pt"
SHA256 = "5ef3df44e42d2db52d4ffe91f83a22ce9925e2acc9abebf453f2c5d22e380033"


def package_path(height=512):
    cache = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
    size = '512' if height == 512 else f'{height}x512'
    return cache / "cam-teleop" / f"wilor-detector-{SHA256[:12]}-{size}-v1.mlpackage"


def build(weights, height):
    import coremltools as ct
    import torch
    from ultralytics import YOLO

    dest = package_path(height)
    if dest.is_dir():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights)).model.float().eval().fuse(verbose=False)
    head = model.model[-1]
    head.export, head.format, head.dynamic = True, "torchscript", False
    sample = torch.zeros(1, 3, height, 512)
    with torch.inference_mode():
        model(sample)  # initialize the three fixed anchor grids before tracing
        traced = torch.jit.trace(model, sample, strict=False, check_trace=False)
    converted = ct.convert(traced, inputs=[ct.TensorType(name="rgb", shape=sample.shape, dtype=np.float16)],
                           outputs=[ct.TensorType(name="prediction", dtype=np.float32)],
                           minimum_deployment_target=ct.target.macOS14,
                           compute_units=ct.ComputeUnit.CPU_AND_NE)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        staged = Path(temp) / dest.name
        converted.save(str(staged))
        try:
            staged.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise


@njit(cache=True, nogil=True)
def _pack_input(rgb, lookup, planar):
    """Write normalized half-float bit patterns directly into the Core ML input."""
    for y in range(rgb.shape[0]):
        for x in range(rgb.shape[1]):
            for channel in range(3):
                planar[channel, y, x] = lookup[rgb[y, x, channel]]


def _load_worker(paths, shared):
    import coremltools as ct
    from viewer import prioritize_video_thread
    global _models, _crop, _normalize, _inputs
    prioritize_video_thread()
    _models = {height: ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
               for height, path in paths.items()}
    _crop = np.frombuffer(shared, np.uint8).reshape(512, 512, 3)
    _normalize = (np.arange(256, dtype=np.float32) / 255.).astype(np.float16).view(np.uint16)
    _inputs = {height: np.empty((1, 3, height, 512), np.float16) for height in paths}


def _detect(shape, height):
    from hand_model import _right_detection
    inputs = _inputs[height]
    _pack_input(_crop[:height], _normalize, inputs[0].view(np.uint16))
    raw = _models[height].predict({"rgb": inputs})["prediction"]
    return _right_detection(raw, shape, height)


class CoreMLDetector:
    def __init__(self):
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        ctx = multiprocessing.get_context('spawn')
        shared = ctx.RawArray('B', 512 * 512 * 3)
        self.crop = np.frombuffer(shared, np.uint8).reshape(512, 512, 3)
        paths = {h: package_path(h) for h in (320, 512) if package_path(h).is_dir()}
        self.heights = sorted(paths)
        self.worker = ProcessPoolExecutor(1, mp_context=ctx, initializer=_load_worker,
                                          initargs=(paths, shared))

    def close(self):
        self.worker.shutdown()

    def __call__(self, rgb):
        from track_io import sample_rgb
        h, w = rgb.shape[:2]
        side = max(h, w)
        step = side / 512.
        # Removing whole 32-pixel strides of letterbox preserves the scale and
        # anchor grid origin. Keep at least half a stride of margin at each edge.
        height = next((n for n in self.heights if h / step + 32 <= n), 512)
        matrix = np.float32([[step, 0, (w - side + step) / 2],
                             [0, step, (h - height * step + step) / 2]])
        sample_rgb(rgb, matrix, self.crop[:height], pad=114)
        # The worker owns Core ML and its Python lock. Only landmarks and the
        # winning box cross the pipe. The input buffer stays mapped in both processes.
        return self.worker.submit(_detect, (h, w), height).result()
