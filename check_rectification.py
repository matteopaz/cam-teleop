"""Measure delivered-view rectification on a recording of a complete checkerboard."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from track_geometry import Rectification
from track_io import replay, rgb_views


def _ordered_like(reference, partner):
    # OpenCV may start its grid scan at a different board corner in the other eye.
    # Choose consistent physical row/column directions without minimizing the vertical
    # error we are about to measure. Square grids can have their axes interchanged.
    def axes(points):
        across = np.mean(np.diff(points, axis=1), axis=(0, 1))
        down = np.mean(np.diff(points, axis=0), axis=(0, 1))
        basis = np.array([across, down])
        return basis / np.maximum(np.linalg.norm(basis, axis=1, keepdims=True), 1e-9)

    ref = axes(reference)
    layouts = [partner]
    if partner.shape[0] == partner.shape[1]:
        layouts.append(partner.swapaxes(0, 1))
    choices = [(grid[::sy, ::sx]) for grid in layouts for sy in (1, -1) for sx in (1, -1)]
    return max(choices, key=lambda points: np.sum(ref * axes(points)))


def corner_residuals(meta, images, pattern, distortion=None):
    wide = meta["cameras"].index("AVCaptureDeviceTypeBuiltInWideAngleCamera")
    rig = Rectification(meta, wide, distortion=distortion)
    corners = []
    for eye, i in enumerate((wide, 1 - wide)):
        gray = cv2.cvtColor(images[i], cv2.COLOR_RGB2GRAY)
        found, points = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            return None
        corners.append(rig.points(points, eye).reshape(pattern[1], pattern[0], 2))
    return (corners[0] - _ordered_like(*corners)).reshape(-1, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--cols", required=True, type=int, help="Number of interior corner columns")
    parser.add_argument("--rows", required=True, type=int, help="Number of interior corner rows")
    parser.add_argument("--distortion", type=Path, help="Two OpenCV coefficient lists in stream order")
    args = parser.parse_args()
    if min(args.rows, args.cols) < 3:
        parser.error("The board must have at least three inner corners along each axis")
    distortion = json.loads(args.distortion.read_text()) if args.distortion else None
    if distortion is not None and (not isinstance(distortion, list) or len(distortion) != 2):
        parser.error("Expected distortion for both cameras in wire order")
    total = 0
    matched = []
    for meta, parts in replay(args.replay):
        total += 1
        diffs = corner_residuals(meta, rgb_views(meta, parts), (args.cols, args.rows), distortion)
        if diffs is not None:
            matched.append(diffs)
    summary = {"frames": total, "stereo_boards": len(matched), "matched_corners": 0,
               "median_abs_vertical_px": None, "p95_abs_vertical_px": None, "median_signed_vertical_px": None}
    if matched:
        diff = np.concatenate(matched)
        vertical = diff[:, 1]
        summary.update(matched_corners=len(vertical),
                       median_abs_vertical_px=float(np.median(np.abs(vertical))),
                       p95_abs_vertical_px=float(np.percentile(np.abs(vertical), 95)),
                       median_signed_vertical_px=float(np.median(vertical)))
    print(json.dumps(summary, indent=2))
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
