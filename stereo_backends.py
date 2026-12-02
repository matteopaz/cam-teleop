"""Dense disparity on rectified stereo images, in pixels of the working grid."""
import math
from concurrent.futures import ThreadPoolExecutor

import cv2
from numba import njit
import numpy as np


FOUNDATION_MODEL = "foundationstereo-vit-l@1"


@njit(cache=True, nogil=True)
def _consistent(left, right, max_disp, scale=1.):
    """Cross-check disparity at the corresponding right pixel in one pass."""
    height, width = left.shape
    result = np.full((height, width), np.nan, np.float32)
    for y in range(height):
        for x in range(width):
            disparity = left[y, x] * scale
            if not 0 < disparity <= max_disp or disparity > x:
                continue
            other = right[y, int(np.rint(x - disparity))] * scale
            if other > 0 and abs(disparity - other) <= 1.:
                result[y, x] = disparity
    return result


class StereoMatcher:
    """Match equal-sized uint8 images. The classical backend also accepts luma planes."""

    def __init__(self, method):
        self.method = method
        self._model = None
        if method == "classical":
            from viewer import prioritize_video_thread
            self.reverse = ThreadPoolExecutor(1, initializer=prioritize_video_thread)
            self.name = "OpenCV StereoSGBM"
        elif method == "neural":
            from fastforks import stereo
            import torch

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            self._model = stereo.load(FOUNDATION_MODEL, mode="portable", device=device,
                                      dtype="float16" if device == "mps" else "float32")
            self.name = f"{FOUNDATION_MODEL} ({self._model.backend})"
        else:
            raise ValueError(f"Unknown stereo method: {method}")

    def compute(self, left_rgb, right_rgb, max_disp_px, mask=None):
        channels_ok = ((left_rgb.ndim == 3 and left_rgb.shape[2] == 3)
                       or (self.method == 'classical' and left_rgb.ndim == 2))
        if not channels_ok or left_rgb.shape != right_rgb.shape or left_rgb.dtype != np.uint8 or right_rgb.dtype != np.uint8:
            raise ValueError("Expected matching uint8 stereo images")
        if not np.isfinite(max_disp_px) or max_disp_px <= 0:
            raise ValueError("Expected a positive maximum disparity in pixels")
        h, w = left_rgb.shape[:2]
        if min(h, w) < 5:
            return np.full((h, w), np.nan, np.float32)
        if self._model is None:
            return self._classical(left_rgb, right_rgb, max_disp_px, mask)
        return self._neural(left_rgb, right_rgb, max_disp_px)

    def _sgbm(self, left, right, max_disp):
        count = max(16, 16 * math.ceil((max_disp + 1) / 16))
        block = 5
        def direction(a, b):
            algo = cv2.StereoSGBM_create(
                minDisparity=0, numDisparities=count, blockSize=block,
                P1=8 * block**2, P2=32 * block**2, uniquenessRatio=8, preFilterCap=31,
                speckleWindowSize=30, speckleRange=1, disp12MaxDiff=1,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
            # SGBM otherwise leaves the first count columns empty, including pixels
            # with a real partner. The final overlap check excludes padding matches.
            a = cv2.copyMakeBorder(a, 0, 0, count, 0, cv2.BORDER_REPLICATE)
            b = cv2.copyMakeBorder(b, 0, 0, count, 0, cv2.BORDER_REPLICATE)
            return algo.compute(a, b)[:, count:]

        backward = self.reverse.submit(direction, right[:, ::-1], left[:, ::-1])
        forward = direction(left, right)
        reverse = backward.result()[:, ::-1]
        return _consistent(forward, reverse, max_disp, 1. / 16)

    def _classical(self, left_rgb, right_rgb, max_disp, mask):
        left, right = left_rgb, right_rgb
        if left.ndim == 3:
            left = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
            right = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
        h, w = left.shape
        span = min(w - 1, max_disp)
        if span <= 96:
            return self._sgbm(left, right, span)

        # Search the full disparity interval at coarse scale, then refine the hand
        # on the calibrated working grid. A refinement miss retains the coarse measurement.
        sw = max(5, round(w * 96 / span))
        sh = max(5, round(h * sw / w))
        small = [cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA) for im in (left, right)]
        scale = sw / w
        coarse = self._sgbm(*small, min(sw - 1, math.ceil(span * scale))) / scale
        result = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_NEAREST)
        samples = result[mask] if mask is not None else result.ravel()
        samples = samples[np.isfinite(samples)]
        margin = math.ceil(3 / scale)
        low, high = np.percentile(samples, [5, 95]) if len(samples) else (0., 0.)
        if high - low > 96:
            low = high = float(np.median(samples))
        start = max(0, math.floor(low) - margin)
        stop = min(math.ceil(span), math.ceil(high) + margin)
        x, _, width, _ = cv2.boundingRect(mask.view(np.uint8)) if mask is not None else (0, 0, w, h)
        pad = stop - start + 16
        begin, end = max(start, x - pad), min(w, x + width + pad)
        if end - begin < 5:
            return result
        fine = self._sgbm(left[:, begin:end], right[:, begin-start:end-start], stop - start) + start
        roi = result[:, begin:end]
        use = np.isfinite(fine) & (~np.isfinite(roi) | (np.abs(roi - fine) <= margin))
        np.copyto(roi, fine, where=use)
        return result

    def _neural(self, left, right, max_disp):
        h, w = left.shape[:2]
        # The checkpoint's cost volume covers 416 disparities at inference scale.
        # Downsample only when necessary, then convert predictions back to crop pixels.
        scale = min(1.0, 400.0 / min(max_disp, w - 1))
        if scale < 1:
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            left = cv2.resize(left, size, interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, size, interpolation=cv2.INTER_AREA)
        sh, sw = left.shape[:2]
        # Replicated margin only for the network's minimum size; fastforks handles stride padding.
        bottom, side = max(0, 32 - sh), max(0, 32 - sw)
        if bottom or side:
            left = cv2.copyMakeBorder(left, 0, bottom, 0, side, cv2.BORDER_REPLICATE)
            right = cv2.copyMakeBorder(right, 0, bottom, 0, side, cv2.BORDER_REPLICATE)
        maps = self._model(np.ascontiguousarray(left), np.ascontiguousarray(right), views="both")

        def full_size(tensor):
            disp = tensor.detach().float().cpu().numpy()[:sh, :sw]
            if (sh, sw) != (h, w):
                disp = cv2.resize(disp, (w, h), interpolation=cv2.INTER_LINEAR) * (w / sw)
            return disp

        return _consistent(full_size(maps.left.disparity), full_size(maps.right.disparity), max_disp)
