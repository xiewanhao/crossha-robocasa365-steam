"""Short-term propagation of a CAP-Net door detection between RGB-D observations."""
import cv2
import numpy as np
from .capnet import Part


def face_angle(points):
    """Unsigned opening against the known fixture front, for vertical hinges only."""
    xy = np.asarray(points[:, :2])
    if len(xy) < 16:
        return None
    rng = np.random.default_rng(15)
    a, b = xy[rng.integers(len(xy), size=(2, 180))]
    delta = b - a
    lengths = np.linalg.norm(delta, axis=1)
    valid = lengths > .055
    if not valid.any():
        return None
    normals = delta[valid, ::-1] * [-1, 1] / lengths[valid, None]
    residual = np.abs(xy @ normals.T - (a[valid] * normals).sum(1))
    support = residual < .007
    inside = support[:, support.sum(0).argmax()]
    if inside.mean() < .48:
        return None
    face = xy[inside]
    _, extent, basis = np.linalg.svd(face - face.mean(0), full_matrices=False)
    if extent[0] < 6 * extent[1]:
        return None
    direction = basis[0]
    return float(np.rad2deg(np.arctan2(abs(direction[1]), abs(direction[0]))))


def propagate(previous, old_rgb, rgb, depth, mask, k, pose):
    src = np.unique(previous.pixels, axis=0).astype(np.float32)[:, None, :]
    gray = lambda image: cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    old, new = gray(old_rgb), gray(rgb)
    dst, ok, _ = cv2.calcOpticalFlowPyrLK(old, new, src, None)
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(new, old, dst, None)
    keep = ok.ravel().astype(bool) & back_ok.ravel().astype(bool)
    keep &= np.linalg.norm(back[:, 0] - src[:, 0], axis=1) < 1.0
    pixels = np.rint(dst[:, 0]).astype(int)
    u, v = pixels.T
    keep &= (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
    pixels = np.unique(pixels[keep], axis=0)
    u, v = pixels.T
    pixels = pixels[mask[v, u] & np.isfinite(depth[v, u]) & (depth[v, u] > 0)]
    if len(pixels) < 20:
        return None
    u, v = pixels.T
    xyz = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(k).T * depth[v, u, None]
    world = xyz @ pose[:3, :3].T + pose[:3, 3]
    if np.linalg.norm(np.median(world, axis=0)-np.median(previous.points, axis=0)) > .13:
        return None
    # Inferred geometry only. A propagated cloud has no newly fitted CAP-Net pose.
    return Part(previous.category, world, pixels, None, None, 0.0)
