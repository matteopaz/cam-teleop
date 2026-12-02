"""Wide-view calibrated stereo and registration. Geometry is in millimetres internally."""
from copy import copy
from dataclasses import dataclass

import cv2
from numba import njit
import numpy as np


PALM_JOINTS = np.array([0, 5, 9, 13, 17])
REGIONS = ["hand_body"] + [name + part for name in ("thumb", "index", "middle", "ring", "little")
                           for part in ("_base", "_distal")]


def _unit(vector):
    length = np.linalg.norm(vector)
    if length < 1e-7:
        raise ValueError("Degenerate hand or rig axes")
    return vector / length


def palm_axes(joints):
    """Columns are little-to-index, wrist-to-knuckles, and their right-handed cross product."""
    x = _unit(joints[5] - joints[17])
    forward = np.mean(joints[PALM_JOINTS[1:]], axis=0) - joints[0]
    z = _unit(np.cross(x, forward))
    return np.column_stack((x, np.cross(z, x), z))


def registered_vertices_mm(hand, fit):
    """Apply the same palm-centered stereo correction used for the fitted joints."""
    center = hand['joints'][PALM_JOINTS].mean(axis=0)
    offsets = (hand['vertices'] - center) * 1000
    return offsets @ np.asarray(fit['model_rotation']).T + fit['palm_mm']


@dataclass
class Crop:
    left: np.ndarray
    right: np.ndarray
    origin: tuple
    max_disp: int
    mask: np.ndarray
    pixel_xy: np.ndarray
    face_map: np.ndarray                # visible triangle at each pixel
    barycentric: np.ndarray             # perspective-correct weights on that triangle
    faces: np.ndarray
    local_vertices: np.ndarray          # articulated surface in palm coordinates, mm
    axes: np.ndarray                    # initial palm axes in the native wide frame
    right_valid: np.ndarray
    rig: object
    joints_mm: np.ndarray                # native wide-camera axes
    surface_z_offset: np.ndarray         # visible surface minus palm center, rectified mm
    surface_region: np.ndarray           # per-pixel frontmost anatomical region; -1 off hand


@dataclass
class StereoRegion:
    rig: object
    origin: tuple
    left: np.ndarray
    right: np.ndarray
    valid_left: np.ndarray
    valid_right: np.ndarray

    def covers(self, uv):
        low = np.maximum(0, np.floor(uv.min(axis=0)))
        high = np.minimum(self.rig.size, np.ceil(uv.max(axis=0)) + 1)
        return np.all(low >= self.origin) and np.all(high <= np.add(self.origin, self.left.shape[:2][::-1]))


class Rectification:
    def __init__(self, meta, wide_index, distortion=None):
        """Optional Brown distortion coefficients follow the original stream's camera order."""
        other = 1 - wide_index
        self.views = [meta["views"][i] for i in (wide_index, other)]
        self.K = [np.asarray(v["K"], dtype=float).reshape(3, 3) for v in self.views]
        if any(k[0, 0] <= 0 or k[1, 1] <= 0 or not np.isfinite(k).all() for k in self.K):
            raise ValueError("Invalid camera intrinsics")
        self.D = ([None, None] if distortion is None else
                  [np.asarray(distortion[i], dtype=float) if distortion[i] is not None else None
                   for i in (wide_index, other)])
        pose = np.asarray(meta["T_1_from_0_mm"], dtype=float).reshape(3, 4)
        r, t = pose[:, :3], pose[:, 3]
        if wide_index == 1:
            r, t = r.T, -r.T @ t
        baseline = -r.T @ t
        self.baseline_mm = np.linalg.norm(baseline)
        self.baseline_midpoint_mm = baseline / 2
        # Positive disparity with wide always serving as the model's reference eye.
        x = _unit(baseline)
        forward = np.array([0., 0., 1.]) + r[2, :]
        y = _unit(np.cross(forward, x))
        self.rot = np.array([x, y, np.cross(x, y)])
        self.rotations = (self.rot, self.rot @ r.T)
        self.scale = 1.
        self.size = (int(self.views[0]["width"]), int(self.views[0]["height"]))
        if abs(x[1]) > abs(x[0]):
            self.size = self.size[::-1]
        w, h = self.size
        self.f = float((self.K[0][0, 0] + self.K[0][1, 1]) / 2)
        self.Krect = np.array([[self.f, 0, (w - 1) / 2],
                               [0, self.f, (h - 1) / 2], [0, 0, 1.]])

    def points(self, uv, eye=0):
        """From delivered wide (eye=0) or partner (eye=1) pixels to global rectified pixels."""
        return cv2.undistortPoints(np.ascontiguousarray(uv, dtype=float).reshape(-1, 1, 2),
                                   self.K[eye], self.D[eye], R=self.rotations[eye],
                                   P=self.Krect).reshape(-1, 2)

    def _scaled(self, factor):
        scaled = copy(self)
        scaled.scale = self.scale * factor
        scaled.size = tuple(max(1, round(n * factor)) for n in self.size)
        scaled.f = self.f * factor
        scaled.Krect = self.Krect.copy()
        scaled.Krect[:2] *= factor
        scaled.Krect[:2, 2] += (factor - 1.) / 2
        return scaled

    def search_region(self, images_in, uv, max_hand_pixels):
        span = np.ptp(uv, axis=0)
        # Keep small/distant hands at native sampling. For larger hands build a
        # calibrated grid at the working scale, before matching or triangulation.
        rig = self
        if max_hand_pixels and max(span) > max_hand_pixels:
            factor = max_hand_pixels / max(span)
            rig = self._scaled(factor)
            uv = (uv + .5) * factor - .5
            span *= factor
        padding = max(16, int(.12 * max(span)))
        # Any column to the left of a hand pixel can be its stereo partner. Crop
        # vertically and past the hand on the right, preserving the entire epipolar search.
        low = np.array([0, max(0, int(np.floor(uv[:, 1].min() - padding)))])
        high = np.minimum(np.ceil(uv.max(axis=0) + padding + 1), rig.size).astype(int)
        x0, y0 = low
        w, h = high - low
        if w < 5 or h < 5:
            return None
        local_k = rig.Krect.copy()
        local_k[:2, 2] -= [x0, y0]
        images, valid = [], []
        for eye, image in enumerate(images_in):
            ih, iw = image.shape[:2]
            if (iw, ih) != (self.views[eye]["width"], self.views[eye]["height"]):
                raise ValueError("Image dimensions disagree with intrinsics")
            mx, my = cv2.initUndistortRectifyMap(self.K[eye], self.D[eye], self.rotations[eye],
                                                 local_k, (w, h), cv2.CV_32FC1)
            images.append(cv2.remap(image, mx, my, cv2.INTER_LINEAR))
            valid.append((mx >= 0) & (my >= 0) & (mx < iw - 1) & (my < ih - 1))
        return StereoRegion(rig, (int(x0), int(y0)), *images, *valid)

    def prepare(self, wide_rgb, other_rgb, hand, max_hand_pixels=0, region=None):
        vertices = np.asarray(hand["vertices"], dtype=float) * 1000
        joints = np.asarray(hand["joints"], dtype=float) * 1000
        if hand["uv"] is None:
            return None
        uv = self.points(hand["uv"])
        faces = np.asarray(hand["faces"], dtype=np.int32)
        if not (np.isfinite(vertices).all() and np.isfinite(joints).all() and np.isfinite(uv).all()):
            return None
        span = np.ptp(uv, axis=0)
        if span.min() < 2:
            return None
        if region is None or not region.covers((uv + .5) * region.rig.scale - .5):
            region = self.search_region((wide_rgb, other_rgb), uv, max_hand_pixels)
        if region is None:
            return None
        rig = region.rig
        uv = (uv + .5) * rig.scale - .5
        low = region.origin
        h, w = region.left.shape[:2]
        center = joints[PALM_JOINTS].mean(axis=0)
        try:
            axes = palm_axes(joints)
        except ValueError:
            return None
        # MANO has already applied the estimated finger rotations and skinning. Express
        # that articulation in its palm frame, removing all six camera-pose components.
        local_vertices = ((vertices - center) @ axes).astype(np.float32)
        offsets = (vertices - center) @ self.rot.T
        # Interpolate in the monocular projection with perspective-correct barycentrics.
        # Some frontends provide root-relative geometry and a separate 2D projection.
        center_z = (self.rot @ center)[2]
        if np.min(offsets[:, 2] + center_z) <= 0:
            center_z = np.max(np.abs(offsets[:, 2])) + max(1., np.ptp(offsets, axis=0).max())
        zbuffer = np.full((h, w), np.inf, dtype=np.float32)
        face_map, bary = _rasterize(uv - low, offsets[:, 2] + center_z, faces, (h, w), zbuffer)
        mask = (face_map >= 0) & region.valid_left
        interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        # Sample the whole interior at roughly uniform image density, up to ~2000 points.
        step = max(1, int(np.ceil(np.sqrt(np.count_nonzero(interior) / 2000))))
        yy, xx = np.nonzero(interior[::step, ::step])
        yy, xx = yy * step, xx * step
        if not mask.any():
            return None
        face_regions = _anatomy(vertices[faces].mean(axis=1), joints).astype(np.int8)
        surface_region = np.where(mask, face_regions[face_map], -1).astype(np.int8)
        zbuffer -= np.float32(center_z)
        zbuffer[~mask] = 0.
        return Crop(region.left, region.right, region.origin, w - 1, mask,
                    np.column_stack((xx, yy)), face_map, bary, faces, local_vertices, axes, region.valid_right,
                    rig, joints, zbuffer, surface_region)


def _rasterize(uv, z, faces, shape, zbuffer=None):
    """Depth-test mesh triangles and retain perspective-correct barycentric coordinates."""
    h, w = shape
    face_map = np.full((h, w), -1, np.int32)
    bary = np.zeros((h, w, 3), np.float32)
    depth = np.full((h, w), np.inf, np.float32) if zbuffer is None else zbuffer
    _draw_triangles(uv, z, faces, depth, face_map, bary)
    return face_map, bary


@njit(cache=True, nogil=True)
def _draw_triangles(uv, z, faces, depth, face_map, bary):
    h, w = depth.shape
    for i in range(len(faces)):
        a, b, c = faces[i]
        za, zb, zc = z[a], z[b], z[c]
        if min(za, zb, zc) <= 0:
            continue
        ax, ay = uv[a]
        bx, by = uv[b]
        cx, cy = uv[c]
        abx, aby = bx - ax, by - ay
        acx, acy = cx - ax, cy - ay
        area = abx * acy - aby * acx
        if abs(area) < 1e-8:
            continue
        x0 = int(np.ceil(max(0., min(ax, bx, cx))))
        x1 = int(np.floor(min(w - 1., max(ax, bx, cx))))
        y0 = int(np.ceil(max(0., min(ay, by, cy))))
        y1 = int(np.floor(min(h - 1., max(ay, by, cy))))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                wb = ((x - ax) * acy - (y - ay) * acx) / area
                wc = (abx * (y - ay) - aby * (x - ax)) / area
                wa = 1. - wb - wc
                if min(wa, wb, wc) < -1e-7:
                    continue
                wa, wb, wc = wa / za, wb / zb, wc / zc
                zz = np.float32(1. / (wa + wb + wc))
                if zz < depth[y, x]:
                    depth[y, x] = zz
                    face_map[y, x] = i
                    bary[y, x, 0] = wa * zz
                    bary[y, x, 1] = wb * zz
                    bary[y, x, 2] = wc * zz


@njit(cache=True, nogil=True)
def _anatomy(surface, joints):
    """Label each visible face by its nearest anatomical segment."""
    best = np.full(len(surface), np.inf)
    labels = np.zeros(len(surface), np.int8)
    for finger in range(5):
        start = 1 + 4 * finger
        for link in range(4):
            first = 0 if link == 0 else start + link - 1
            last = start + link
            ax, ay, az = joints[first]
            bx, by, bz = joints[last] - joints[first]
            length_sq = max(bx * bx + by * by + bz * bz, 1e-9)
            for i in range(len(surface)):
                x, y, z = surface[i]
                x, y, z = x - ax, y - ay, z - az
                u = min(1., max(0., (x * bx + y * by + z * bz) / length_sq))
                distance = (x - u * bx)**2 + (y - u * by)**2 + (z - u * bz)**2
                if distance < best[i]:
                    best[i] = distance
                    labels[i] = 0 if link == 0 else 1 + 2 * finger + int(link > 1)
    return labels


def _surface_consensus(crop, supported, center_depth, fb, roi_origin):
    """Robustly fit a palm-depth offset and small residual tilt to distributed stereo rays."""
    x, y = (crop.pixel_xy - roi_origin).T
    take = supported[y, x]
    if take.sum() < 24:
        return None
    x, y = x[take], y[take]
    depths = center_depth[y, x].astype(float)
    anchor = np.median(depths)
    mm_per_pixel = anchor / crop.rig.f
    if mm_per_pixel <= 0:
        return None
    origin = np.array([np.median(x), np.median(y)])
    xy = (np.column_stack((x, y)) - origin) * mm_per_pixel
    # Avoid using one thin visible strip as a whole-hand reference.
    spread = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(xy.T)), 0))
    if spread[0] < 5 or spread[1] < 10:
        return None

    regions = crop.surface_region[y + roi_origin[1], x + roi_origin[0]]
    design = np.column_stack((np.ones(len(x)), xy))
    # Cap influence per 15 mm square; give the less articulated hand body more weight.
    cell_xy = np.floor(xy / 15).astype(int)
    cell_id = cell_xy[:, 0] * (np.ptp(cell_xy[:, 1]) + 1) + cell_xy[:, 1]
    _, tile, density = np.unique(cell_id, return_inverse=True, return_counts=True)
    balance = np.minimum(1., 16. / density[tile]) * np.where(regions == 0, 2., 1.)
    xyz = np.array([anchor, 0., 0.])
    scale = max(7., anchor**2 / fb)
    for _ in range(5):
        error = depths - design @ xyz
        w = np.sqrt(balance / (1. + (error / scale)**2))
        xyz = np.linalg.lstsq(design * w[:, None], depths * w, rcond=None)[0]
        # A grossly wrong finger must not be explained away as an implausible palm tilt.
        slope = np.linalg.norm(xyz[1:])
        if slope > .5:
            xyz[1:] *= .5 / slope
            xyz[0] = np.median(depths - xy @ xyz[1:])
    residual = depths - design @ xyz
    mad = np.median(np.abs(residual - np.median(residual)))
    if np.median(np.abs(residual)) > max(25., 2. * anchor**2 / fb):
        return None
    return xyz, origin, mm_per_pixel, min(12., 1.4826 * mad)


@njit(cache=True, nogil=True)
def _local_support(in_range, depth, center_depth, z_offset, region, fb):
    # Vote on each undirected edge once. A depth discontinuity or a different
    # digit cannot vote across a self-occlusion.
    h, w = depth.shape
    eligible = np.zeros((h, w), np.uint8)
    agreed = np.zeros((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            if not in_range[y, x]:
                continue
            digit = (region[y, x] + 1) // 2
            for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
                yy, xx = y + dy, x + dx
                if yy >= h or xx < 0 or xx >= w or not in_range[yy, xx]:
                    continue
                if (region[yy, xx] + 1) // 2 != digit or abs(z_offset[y, x] - z_offset[yy, xx]) > 8.:
                    continue
                eligible[y, x] += 1
                eligible[yy, xx] += 1
                far = max(depth[y, x], depth[yy, xx])
                if abs(center_depth[y, x] - center_depth[yy, xx]) <= 3. + far * far / fb:
                    agreed[y, x] += 1
                    agreed[yy, xx] += 1
    return in_range & (agreed >= 2) & (2 * agreed >= eligible)


def filter_hand_disparity(crop, raw):
    """Return measured disparity on the visible hand, retaining only supported pixels.

    The z-buffer supplies the relative depth of the visible skin at each pixel. Adjacent
    depths may differ across bent fingers even when their implied palm depths agree.
    Neither local voting nor the hand-wide model invents or averages disparity values.
    """
    if raw.shape != crop.mask.shape:
        raise ValueError("Disparity and rectified hand crop must have equal dimensions")
    fb = crop.rig.f * crop.rig.baseline_mm
    x0, y0, w, h = cv2.boundingRect(crop.mask.view(np.uint8))
    roi = np.s_[y0:y0 + h, x0:x0 + w]
    raw_roi = raw[roi]
    surface = crop.mask[roi] & np.isfinite(raw_roi) & (raw_roi > 0)
    in_range = surface.copy()
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    partner = x0 + x - np.rint(raw_roi)
    in_range &= (partner >= 0) & (partner < raw.shape[1])
    if not crop.right_valid.all():
        columns = np.where(in_range, partner, 0).astype(np.int32)
        in_range &= np.take_along_axis(crop.right_valid[y0:y0 + h], columns, axis=1)
    depth = np.zeros((h, w), np.float32)
    np.divide(fb, raw_roi, where=in_range, out=depth)
    offsets = crop.surface_z_offset[roi]
    regions = crop.surface_region[roi]
    center_depth = depth - offsets
    local = _local_support(in_range, depth, center_depth, offsets, regions, fb)
    accepted = local
    consensus = _surface_consensus(crop, local, center_depth, fb, (x0, y0))
    if consensus is not None:
        plane, origin, scale, scatter = consensus
        predicted = (np.float32(plane[0]) + (x - np.float32(origin[0])) * np.float32(scale * plane[1])
                     + (y - np.float32(origin[1])) * np.float32(scale * plane[2]) + offsets)
        # Absolute model uncertainty grows toward the fingertips. The stereo tolerance
        # grows with range and is evaluated at the consensus prediction, so an erroneously
        # distant patch cannot inflate its own tolerance.
        shape_tol = np.where(regions == 0, 16., np.where(regions % 2 == 1, 22., 30.)).astype(np.float32)
        tolerance = np.sqrt(shape_tol**2 + (2. * predicted**2 / fb)**2 + np.float32(2.5 * scatter)**2)
        accepted = local & (np.abs(depth - predicted) <= tolerance)

    clean = np.full(raw.shape, np.nan, np.float32)
    np.copyto(clean[roi], raw_roi, where=accepted, casting="unsafe")
    raw_count, range_count, local_count, clean_count = (
        int(np.count_nonzero(m)) for m in (surface, in_range, local, accepted))
    return clean, {"raw_hand_pixels": raw_count, "accepted_hand_pixels": clean_count,
                   "rejected_range_or_overlap": raw_count - range_count,
                   "rejected_local": range_count - local_count,
                   "rejected_surface": local_count - clean_count,
                   "surface_consensus_available": consensus is not None}


@njit(cache=True, nogil=True)
def _weighted_moments(local, cloud, rotation, center, sigma_sq, base_weight):
    # Accumulate the sufficient statistics for an IRLS Kabsch update in one
    # traversal. This includes every point in the final solve.
    source = np.zeros(3)
    target = np.zeros(3)
    cross = np.zeros((3, 3))
    total = 0.
    for i in range(len(local)):
        distance_sq = 0.
        for j in range(3):
            delta = center[j] - cloud[i, j]
            for k in range(3):
                delta += rotation[j, k] * local[i, k]
            distance_sq += delta * delta
        weight = base_weight[i] / (sigma_sq[i] + distance_sq)
        total += weight
        for j in range(3):
            weighted = weight * local[i, j]
            source[j] += weighted
            target[j] += weight * cloud[i, j]
            for k in range(3):
                cross[j, k] += weighted * cloud[i, k]
    return source / total, target / total, cross / total


def _rigid_update(local, cloud, seed, rotation, center, sigma_sq, base_weight):
    source_mean, target_mean, cross = _weighted_moments(local, cloud, rotation, center, sigma_sq, base_weight)
    cross -= np.outer(source_mean, target_mean)
    # Break exact ties (e.g. rotation about a measured line) with the image pose.
    # The covariance and this numerical perturbation both have units of mm squared.
    u, _, vt = np.linalg.svd(cross + 1e-8 * seed.T)
    v = vt.T.copy()
    if np.linalg.det(v @ u.T) < 0:
        v[:, -1] *= -1
    rotation = v @ u.T
    return rotation, target_mean - rotation @ source_mean


def _register_cloud(local, cloud, seed, sigma, base_weight):
    """Robust paired 3D registration. Column-vector convention: cloud = R local + t."""
    # Initialize robust weights on a uniform subset. The final weighted solve always
    # includes every measured point, even tiny disjoint patches missed by the subset.
    step = max(1, (len(local) + 4095) // 4096)
    q, p = local[::step], cloud[::step]
    sigma_sq = sigma**2
    rotation = seed
    center = np.median(p - q @ seed.T, axis=0)
    for _ in range(7):
        next_rotation, next_center = _rigid_update(q, p, seed, rotation, center,
                                                  sigma_sq[::step], base_weight[::step])
        converged = (np.linalg.norm(next_center - center) < .001 and
                     np.linalg.norm(next_rotation - rotation) < 1e-5)
        rotation, center = next_rotation, next_center
        if converged:
            break
    if step > 1:
        rotation, center = _rigid_update(local, cloud, seed, rotation, center, sigma_sq, base_weight)
    return rotation, center


@njit(cache=True, nogil=True)
def _surface_pairs(mask, disparity, right_valid, faces, face_map, bary, vertices, cx, cy, f, fb):
    """Gather matching metric points in one pass without expanding an array of triangles per pixel."""
    capacity = np.count_nonzero(mask)
    x = np.empty(capacity, np.int32)
    y = np.empty(capacity, np.int32)
    local = np.empty((capacity, 3), np.float64)
    cloud = np.empty_like(local)
    count = 0
    for row in range(mask.shape[0]):
        for col in range(mask.shape[1]):
            if not mask[row, col]:
                continue
            d = disparity[row, col]
            if not np.isfinite(d) or d <= 0:
                continue
            partner = round(col - d)
            if partner < 0 or partner >= mask.shape[1] or not right_valid[row, partner]:
                continue
            z = fb / d
            cloud[count, 0] = (col - cx) * z / f
            cloud[count, 1] = (row - cy) * z / f
            cloud[count, 2] = z
            face = faces[face_map[row, col]]
            for axis in range(3):
                local[count, axis] = (bary[row, col, 0] * vertices[face[0], axis]
                                      + bary[row, col, 1] * vertices[face[1], axis]
                                      + bary[row, col, 2] * vertices[face[2], axis])
            x[count], y[count] = col, row
            count += 1
    return x[:count], y[:count], local[:count], cloud[:count]


@njit(cache=True, nogil=True)
def _residuals(local, cloud, rotation, center, f, fb, scale):
    n = len(local)
    reproj, disparity_error, surface_error = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        x = center[0] + (rotation[0, 0]*local[i, 0] + rotation[0, 1]*local[i, 1] + rotation[0, 2]*local[i, 2])
        y = center[1] + (rotation[1, 0]*local[i, 0] + rotation[1, 1]*local[i, 1] + rotation[1, 2]*local[i, 2])
        z = center[2] + (rotation[2, 0]*local[i, 0] + rotation[2, 1]*local[i, 1] + rotation[2, 2]*local[i, 2])
        tx, ty, tz = cloud[i]
        depth = max(.001, z)
        reproj[i] = f / scale * np.hypot(x / depth - tx / tz, y / depth - ty / tz)
        disparity_error[i] = abs(fb / depth - fb / tz) / scale
        surface_error[i] = np.sqrt((x-tx)**2 + (y-ty)**2 + (z-tz)**2)
    return reproj, disparity_error, surface_error


def fit_pose(crop, disparity):
    """Fit one proper rigid transform to this frame's dense measured surface, in mm."""
    rig = crop.rig
    if disparity.shape != crop.mask.shape:
        raise ValueError("Expected disparity on the rectified crop grid")
    fb = rig.f * rig.baseline_mm
    cx, cy = rig.Krect[:2, 2] - crop.origin
    x, y, local, cloud = _surface_pairs(crop.mask, disparity, crop.right_valid, crop.faces,
                                        crop.face_map, crop.barycentric, crop.local_vertices, cx, cy, rig.f, fb)
    if len(x) == 0:
        return dict(valid=False, reason="no_stereo_points", palm_mm=None, orientation=None,
                    joints_mm=None, confidence={"position": "unavailable", "orientation": "unavailable"},
                    diagnostics={"available_samples": 0, "accepted_samples": 0})

    z = cloud[:, 2]
    # Balance correlated measurements within a patch. The metric uncertainty of a
    # pixel of disparity grows quadratically with distance.
    width, height = max(int(np.ptp(x)), 1), max(int(np.ptp(y)), 1)
    tile = 6 * np.minimum((y - y.min()) * 6 // height, 5) + np.minimum((x - x.min()) * 6 // width, 5)
    counts = np.bincount(tile)
    base_weight = np.minimum(1., np.median(counts[counts > 0]) / counts[tile])
    sigma = np.hypot(4., z**2 / fb)
    rotation, center = _register_cloud(local, cloud, rig.rot @ crop.axes, sigma, base_weight)

    reproj, disparity_error, surface_error = _residuals(
        local, cloud, np.ascontiguousarray(rotation), center, rig.f, fb, rig.scale)
    good = (disparity_error <= 2.) & (reproj <= 8.)
    good_fraction = np.average(good, weights=base_weight)
    median_reproj = float(np.median(reproj))
    trusted = good.sum() >= 6 and good_fraction >= .5 and median_reproj <= max(4., .055 * np.hypot(width, height) / rig.scale)
    # Quantify the spatial leverage of inliers without vetoing any fitted transform.
    spread = np.zeros(3)
    if good.sum() >= 3:
        support = local[good]
        cov = np.cov(support.T, aweights=base_weight[good], ddof=0)
        spread = np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0))
    broad = spread[1] >= 8 and spread[2] >= 14
    cells = int(np.count_nonzero(np.bincount(tile[good])))
    confidence = "supported" if trusted and broad and cells >= 4 else "model_dependent"
    if not trusted:
        confidence = "weak"
    axes = rig.rot.T @ rotation
    palm = rig.rot.T @ center
    correction = axes @ crop.axes.T
    joints = crop.joints_mm
    fitted = (joints - joints[PALM_JOINTS].mean(axis=0)) @ correction.T + palm
    indices = np.flatnonzero(good)
    preview = indices[::max(1, int(np.ceil(len(indices) / 180)))]
    return dict(valid=True, reason="ok" if trusted else "weak_stereo", palm_mm=palm.tolist(),
                orientation=axes.tolist(), model_rotation=correction.tolist(), joints_mm=fitted.tolist(),
                confidence={"position": confidence, "orientation": confidence},
                diagnostics={"accepted_samples": int(good.sum()), "available_samples": len(x),
                             "weighted_inlier_fraction": float(good_fraction),
                             "tiles": cells, "spread_mm": spread.tolist(),
                             "regions": [REGIONS[i] for i in np.flatnonzero(np.bincount(crop.surface_region[y[good], x[good]]))],
                             "mean_surface_error_mm": float(np.mean(surface_error)),
                             "median_surface_error_mm": float(np.median(surface_error)),
                             "median_disparity_residual_px": float(np.median(disparity_error)),
                             "median_reprojection_residual_px": median_reproj,
                             "accepted_crop_xy": np.column_stack((x[preview], y[preview])).tolist()})
