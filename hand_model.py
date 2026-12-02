"""Fit one anatomical right hand in the wide image. Inputs are RGB, outputs use camera axes."""
import argparse
import contextlib
import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


WILOR = ("warmshao/WiLoR-mini", "b00adea9a6843bbb4c9042109c5eb29ab2a59dea")
DETECTOR = ("BasinShapers/wilor-mlx", "6114001491512c790f950934be776b99a88504b0")
FAH = ("noahcao/FAH", "351b27d1c181c0fe12a7986034b1f3510837a271")
WILOR_FILES = (
    (DETECTOR, "hand-detector.safetensors", "266890896e0ac1b46c39fe48035c09e90e41b36cd8d79c11e483234fafc5bdf3"),
    (WILOR, "pretrained_models/wilor_final.ckpt", "3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2"),
    (WILOR, "pretrained_models/mano_mean_params.npz", "efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988"),
)
FAH_NAMES = {"fah-l": "fah", "fah-h": "fah-h"}


def _download(repo, filename, *, offline=False, directory=None):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo[0], filename, revision=repo[1],
                                local_dir=directory, local_files_only=offline))


def _verify(path, expected):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch for {path.name}")


def _fah_dirs():
    home = Path(os.environ.get("FAH_HOME", "~/.cache/fah")).expanduser()
    return tuple(Path(os.environ.get(key, home / sub)).expanduser() for key, sub in (
        ("FAH_WEIGHTS", "weights"), ("FAH_SAM3D", "sam-3d-body-dinov3"), ("MANO_DIR", "mano")))


def _fah_missing(name):
    weights, sam, mano = _fah_dirs()
    files = [weights / FAH_NAMES[name] / item for item in ("model.pt", "config.json")]
    files += [weights / "shared" / item for item in ("detector.pt", "mesh_fitter.pt")]
    files += [sam / "model_config.yaml", sam / "assets/mhr_model.pt",
              mano / "MANO_RIGHT.pkl", mano / "MANO_LEFT.pkl"]
    return [str(path) for path in files if not path.is_file()]


def _default_model():
    available = importlib.util.find_spec("fah") and not _fah_missing("fah-l")
    return "fah-l" if available else "wilor"


def setup_hand(name):
    """Fetch pinned public assets and verify digests before model construction."""
    if name == "auto":
        name = _default_model()
    if name == "wilor":
        for repo, filename, digest in WILOR_FILES:
            _verify(_download(repo, filename), digest)
        if sys.platform == 'darwin':
            from coreml_detector import WEIGHTS, SHA256, build
            weights = _download(WILOR, WEIGHTS)
            _verify(weights, SHA256)
            for height in (512, 320):
                build(weights, height)
        return
    weights, sam, _ = _fah_dirs()
    family = FAH_NAMES[name]
    manifest = _download(FAH, "SHA256SUMS", directory=weights)
    hashes = {line.split()[1]: line.split()[0] for line in manifest.read_text().splitlines()}
    for filename in (f"{family}/config.json", f"{family}/model.pt", "shared/detector.pt", "shared/mesh_fitter.pt"):
        _verify(_download(FAH, filename, directory=weights), hashes[filename])
    if not (sam / "model_config.yaml").is_file() or not (sam / "assets/mhr_model.pt").is_file():
        import fah
        fah.download_sam3d(str(sam))
    missing = _fah_missing(name)
    if missing:
        raise FileNotFoundError("FAH requires the converted MANO assets: " + ", ".join(missing))
    if name == "fah-l":
        subprocess.run([sys.executable, "-m", "fah.build_coreml", "--backbone", "l",
                        "--weights", str(weights), "--sam3d", str(sam), "--pose_precision", "float32"],
                       check=True)


def _project(xyz, K):
    uvw = xyz @ K.T
    return uvw[:, :2] / uvw[:, 2:3]


def _wilor_translation(joints, pixels, K):
    """Align a metric camera-oriented hand to detector landmarks with translation only."""
    from scipy.optimize import least_squares

    homogeneous = np.column_stack((pixels, np.ones(len(pixels))))
    rays = np.linalg.solve(K, homogeneous.T).T
    xy = rays[:, :2] / rays[:, 2:3]
    # X + tx = x*(Z + tz) and Y + ty = y*(Z + tz).
    A = np.tile(np.eye(2, 3), (len(joints), 1))
    A[:, 2] = -xy.ravel()
    b = (xy * joints[:, 2:3] - joints[:, :2]).ravel()
    initial, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    z_min = max(0., -float(joints[:, 2].min())) + 0.001
    if rank < 3 or initial[2] <= z_min:
        return None

    def residual(t):
        return (_project(joints + t, K) - pixels).ravel()

    return least_squares(residual, initial, bounds=([-np.inf, -np.inf, z_min], np.inf),
                         loss="soft_l1", f_scale=3.0, max_nfev=16).x


def _wilor_articulation(params, mano):
    """Skin the positionless fingers, then orient them only for image association."""
    import mlx.core as mx
    from track_geometry import PALM_JOINTS

    vertices, joints = mano(global_orient=mx.eye(3).reshape(1, 1, 3, 3),
                            hand_pose=params['hand_pose'], betas=params['betas'])
    center = joints[0, mx.array(PALM_JOINTS)].mean(axis=0)
    # MANO's global rotation is rigid about the wrist. Palm centering cancels
    # that pivot, so no second skinning pass is needed to recover its image axes.
    rotation = params['global_orient'][0, 0]
    def orient(points):
        return mx.sum((points[0] - center)[:, None, :] * rotation[None], axis=2)
    return orient(joints), orient(vertices)


def _sample_crop(image, cx, cy, size, n, pad=None):
    """WiLoR bilinear sampling at the original pixel centers, in one GPU graph."""
    import mlx.core as mx

    h, w = image.shape[:2]
    grid = ((mx.arange(n, dtype=mx.float32) + .5) / n - .5) * size
    x, y = cx + grid, cy + grid
    ix, iy = mx.clip(x, 0, w - 1), mx.clip(y, 0, h - 1)
    x0, y0 = ix.astype(mx.int32), iy.astype(mx.int32)
    x1, y1 = mx.minimum(x0 + 1, w - 1), mx.minimum(y0 + 1, h - 1)
    fx, fy = (ix - x0)[None, :, None], (iy - y0)[:, None, None]
    # Gather uint8 first. Only the small sampled crop needs floating-point RGB.
    top = image[y0[:, None], x0] * (1 - fx) + image[y0[:, None], x1] * fx
    bot = image[y1[:, None], x0] * (1 - fx) + image[y1[:, None], x1] * fx
    crop = top * (1 - fy) + bot * fy
    if pad is not None:
        valid = ((x >= 0) & (x <= w - 1))[None, :] & ((y >= 0) & (y <= h - 1))[:, None]
        crop = mx.where(valid[..., None], crop, pad)
    return crop.astype(mx.uint8)


def _right_detection(raw, shape, input_height=512):
    from wilor_mlx.pipeline import _nms_mlx

    # MLX and NumPy see the same evaluated output on Apple silicon. Do the tiny
    # confidence/NMS selection in one host read instead of several GPU round trips.
    pred = np.asarray(raw[0])
    score = pred[4:6].max(axis=0)
    candidates = np.flatnonzero(score >= .3)
    if not candidates.size:
        return None
    boxes = pred[:4, candidates].T
    keep = _nms_mlx(boxes, score[candidates])
    h, w = shape[:2]
    side = max(h, w)
    factor = side / 512.
    offset = np.array([(side - w) / 2, (input_height * factor - h) / 2])
    for i in keep:
        j = candidates[i]
        if pred[5, j] <= pred[4, j]:
            continue
        cx, cy = boxes[i, :2] * factor - offset
        size = 2.5 * max(boxes[i, 2:]) * factor
        pixels = pred[6:, j].reshape(21, 3)[:, :2] * factor - offset
        return np.float32([cx, cy, size]), pixels, float(score[j])
    return None


def requires_full_hand(image, detection):
    """Use the full image grid for small hands, poor illumination or uncertain crops."""
    if os.environ.get('CAMTELEOP_WILOR_FULL_GRID') == '1':
        return True
    box, points, score = detection
    h, w = image.shape[:2]
    span = box[2] / 2.5  # original detector box's longer side in native image pixels
    # Pooling was stable for close, clearly visible hands. Smaller hands and
    # truncated crops were sensitive to peripheral image patches in replay.
    if score < .85 or span < 256 or not np.isfinite(points).all():
        return True
    margin = span * .05
    if (points[:, 0].min() < margin or points[:, 1].min() < margin or
            points[:, 0].max() >= w - margin or points[:, 1].max() >= h - margin):
        return True
    xy = np.rint(points).astype(np.int32)
    if hasattr(image, 'y'):
        light = image.y[xy[:, 1], xy[:, 0]]
    else:
        light = image[xy[:, 1], xy[:, 0]].mean(axis=1)
    level = np.median(light)
    return bool(level < 48 or level > 225)


def _spatial_blocks(backbone):
    """Keep full-resolution hand patches, sharing only the surrounding context updates."""
    import mlx.core as mx

    # WiLoR's 2.5x hand box supplies a 16x12 patch grid. Preserve every central
    # 8x8 patch, including the complete detector box and a margin for rounding.
    # The 16 pose, one shape and one camera token always remain independent.
    groups = [[i] for i in range(18)]
    background = {}
    for y in range(16):
        for x in range(12):
            index = 18 + 12 * y + x
            if 4 <= y < 12 and 2 <= x < 10:
                groups.append([index])
            else:
                background.setdefault((y // 4, x // 4), []).append(index)
    groups.extend(background.values())
    means = np.zeros((len(groups), 210), np.float16)
    owners = np.empty(210, np.int32)
    for i, group in enumerate(groups):
        means[i, group] = 1 / len(group)
        owners[group] = i
    means, owners = mx.array(means), mx.array(owners)
    # A grouped key represents multiple image patches in the attention softmax.
    mass = mx.log(mx.array([len(group) for group in groups], dtype=mx.float32)).astype(mx.float16)
    blocks = backbone.blocks[2:-2]

    def middle(full):
        initial = means @ full
        x = initial
        for block in blocks:
            attn = block.attn
            batch, n, channels = x.shape
            heads = attn.num_heads
            qkv = attn.qkv(block.norm1(x)).reshape(batch, n, 3, heads, channels // heads)
            q, k, v = qkv.transpose(2, 0, 3, 1, 4)
            v = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale,
                                                     mask=mass[None, None, None, :])
            x = x + attn.proj(v.transpose(0, 2, 1, 3).reshape(batch, n, channels))
            x = x + block.mlp(block.norm2(x))
        # Return the accumulated update to each original residual for refinement.
        return full + (x - initial)[:, owners]

    backbone.blocks = [*backbone.blocks[:2], middle, *backbone.blocks[-2:]]


def _compile_wilor(model, detector):
    import mlx.core as mx
    from mlx.utils import tree_map
    from wilor_mlx.detector import Conv
    from mlx import nn

    # The upstream implementations look up these fixed indices in Python. Keep
    # them on the host so tracing the graph never synchronizes the GPU for them.
    model.mano.parents = np.asarray(model.mano.parents)
    if detector is not None:
        detector.pose.stride = detector.pose.stride.tolist()
        # Fold inference batch norms into the original convolution kernels.
        for _, block in detector.named_modules():
            if isinstance(block, Conv):
                bn = block.bn
                gain = bn.weight * mx.rsqrt(bn.running_var + bn.eps)
                block.conv.weight = block.conv.weight * gain[:, None, None, None]
                block.conv.bias = bn.bias - bn.running_mean * gain
                block.bn = nn.Identity()
        detector.set_dtype(mx.float16)
        mx.eval(detector.parameters())
    model.backbone.set_dtype(mx.float16)
    mx.eval(model.backbone.parameters())
    # Both graphs share every learned tensor. Only their patch layout differs.
    from copy import copy
    full_backbone = model.backbone
    sparse_backbone = copy(full_backbone)
    _spatial_blocks(sparse_backbone)
    # The reference implementation normalizes each image separately. Suppress
    # updates to unused running statistics when tracing the two inference graphs.
    for _, module in model.refine_net.named_modules():
        if isinstance(module, nn.BatchNorm) and module.training:
            module.track_running_stats = False

    @mx.compile
    def detect(image):
        h, w = image.shape[:2]
        crop = _sample_crop(image, w / 2., h / 2., max(h, w), 512, pad=114)
        return detector(crop[None].astype(mx.float16) / 255.)

    def pose_graph(backbone):
        @mx.compile
        def run(crop):
            rgb = (crop[None].astype(mx.float32) / 255. - model.IMAGE_MEAN) / model.IMAGE_STD
            features = backbone(rgb[:, :, 32:-32].astype(mx.float16))
            params, camera, mano_features, image_features = tree_map(lambda a: a.astype(mx.float32), features)
            vertices, _ = model.mano(**params)
            refined = model.refine_net(image_features, vertices, camera, mano_features,
                                       mx.full((1, 2), model.FOCAL_LENGTH))
            joints, surface = _wilor_articulation(refined, model.mano)
            return joints, surface, refined['global_orient'].reshape(3, 3), refined['hand_pose'].reshape(15, 3, 3)
        return run

    full_graph, sparse_graph = pose_graph(full_backbone), pose_graph(sparse_backbone)
    def articulate(crop, full):
        return (full_graph if full else sparse_graph)(crop)

    return detect, articulate


def _load_wilor(ckpt, means, detector=None):
    import mlx.core as mx
    from wilor_mlx import WiLoR
    with contextlib.redirect_stdout(sys.stderr):
        model = WiLoR.from_pytorch_checkpoint(str(ckpt), None, str(means))
    detect, articulate = _compile_wilor(model, detector)
    mx.clear_cache()
    recommended = mx.device_info()['max_recommended_working_set_size']
    mx.set_wired_limit(min(mx.get_active_memory(), recommended // 4))
    return (detect, articulate, np.asarray(model.mano.faces, dtype=np.int32),
            np.asarray(model.mano.lbs_weights), np.asarray(model.mano.parents))


class HandModel:
    """Single wide-eye estimator. Geometry is in meters and native image pixels."""

    def __init__(self, model="auto"):
        if model == "auto":
            model = _default_model()
        self._map_key = None
        self._undistort_maps = None
        self.kind = model
        if model == "wilor":
            from coreml_detector import CoreMLDetector, package_path
            from wilor_worker import WiLoRWorker

            detector_path, ckpt, means = (_download(repo, file, offline=True)
                                          for repo, file, _ in WILOR_FILES)
            self.cpu_detector = CoreMLDetector() if package_path().is_dir() else None
            if self.cpu_detector:
                self.regressor = WiLoRWorker(ckpt, means)
                self.faces, self.skin_weights, self.bone_parents = self.regressor.geometry
                self.name = 'wilor-coreml-mlx'
            else:
                from wilor_mlx.detector import HandDetector
                detector = HandDetector.from_pretrained(str(detector_path))
                (self.detect, self.articulate, self.faces, self.skin_weights,
                 self.bone_parents) = _load_wilor(ckpt, means, detector)
                self.name = 'wilor-mlx-mixed'
        elif model in FAH_NAMES:
            missing = _fah_missing(model)
            if missing:
                raise FileNotFoundError(f"Missing {model} assets. Run hand_model.py --setup --model {model}. "
                                        + ", ".join(missing))
            import fah

            weights, sam, mano = _fah_dirs()
            self.model = fah.load(FAH_NAMES[model], mode="image", mesh="mano", device="mps",
                                  weights=str(weights), sam3d=str(sam), mano_dir=str(mano),
                                  coreml=model == "fah-l", dtype="float32")
            from fah.mano_procrustes import ManoProcrustes
            self.parts = ManoProcrustes(str(mano))
            self.skin_weights, self.bone_parents = self.parts.W, self.parts.parents
            self.faces = np.asarray(self.model.faces, dtype=np.int32)
            self.name = model + ("-coreml" if "pose_coreml" in self.model.args else "-mps")
        else:
            raise ValueError(f"Unknown hand model: {model}")

    def detect_right(self, rgb):
        return self.cpu_detector(rgb)

    def estimate(self, rgb, K, distortion=None, *, detection=..., articulation=None):
        import cv2

        K = np.asarray(K, dtype=np.float64)
        distorted = distortion is not None and np.any(distortion)
        if distorted:
            # Fit in a pinhole image. Return observed pixels on the original image grid.
            D = np.asarray(distortion, dtype=np.float64)
            h, w = rgb.shape[:2]
            key = (w, h, K.tobytes(), D.tobytes())
            if self._map_key != key:
                self._undistort_maps = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_16SC2)
                self._map_key = key
            rgb = cv2.remap(rgb, *self._undistort_maps, cv2.INTER_LINEAR)
        can_project = True
        if self.kind == "wilor":
            if self.cpu_detector:
                if detection is ...:
                    detection = self.detect_right(rgb)
                if detection is None:
                    return None
                box, pixels, score = detection
                if articulation is None:
                    articulation = self.regressor(rgb, box, full=requires_full_hand(rgb, detection))
            else:
                import mlx.core as mx
                image = mx.from_dlpack(rgb)
                detection = _right_detection(self.detect(image), rgb.shape)
                if detection is None:
                    return None
                box, pixels, score = detection
                crop = _sample_crop(image, *box, 256)
                articulation = self.articulate(crop, full=requires_full_hand(rgb, detection))
                mx.eval(articulation)
            joints, vertices, root_rotation, finger_rotations = (np.asarray(a, dtype=np.float64) for a in articulation)
            if not np.isfinite(joints).all() or not np.isfinite(pixels).all():
                return None
            t = _wilor_translation(joints, pixels, K)
            can_project = t is not None
            if can_project:
                joints = joints + t
                vertices = vertices + t
        else:
            hands = self.model(np.ascontiguousarray(rgb[:, :, ::-1]), K=K)
            right = max((d for d in hands if d["is_right"]), key=lambda d: d["score"], default=None)
            if right is None:
                return None
            joints = np.asarray(right["joints3d"], dtype=np.float64)
            vertices = np.asarray(right["verts3d"], dtype=np.float64)
            pixels = np.asarray(right["joints2d"], dtype=np.float64)
            score = right["score"]

        if (not np.isfinite(vertices).all() or not np.isfinite(joints).all() or
                not np.isfinite(pixels).all()):
            return None
        can_project = can_project and np.all(vertices[:, 2] > 0)
        uv = None
        if distorted:
            zero = np.zeros(3)
            if can_project:
                uv = cv2.projectPoints(vertices, zero, zero, K, D)[0].reshape(-1, 2)
            # The detector's 2D joints are independent image evidence.
            unit_rays = np.linalg.solve(K, np.column_stack((pixels, np.ones(len(pixels)))).T).T
            pixels = cv2.projectPoints(unit_rays, zero, zero, K, D)[0].reshape(-1, 2)
        elif can_project:
            uv = _project(vertices, K)
        hand = dict(model=self.name, score=float(score), joints=joints, joints2d=pixels,
                    vertices=vertices, uv=uv, faces=self.faces)
        if self.kind == "wilor":
            hand.update(root_rotation=root_rotation, finger_rotations=finger_rotations)
        return hand


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true", required=True)
    parser.add_argument("--model", choices=("auto", "fah-l", "fah-h", "wilor"), default="auto")
    args = parser.parse_args()
    setup_hand(args.model)
