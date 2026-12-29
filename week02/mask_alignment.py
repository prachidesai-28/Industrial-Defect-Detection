"""PHASE 5 - Does an augmented image still line up with its mask?

The image and the mask are tested separately against the un-augmented originals, using the
saved files. Each is moved back with the inverse of the recorded transformation; if one was
moved differently from the other, it no longer fits.
"""
import cv2
import numpy as np

SEARCH = 6             # how far (pixels) to look for a better position
MAX_SHIFT = 1.5        # largest accepted shift in pixels
MIN_MATCH = 0.90       # lowest accepted similarity of image and defect pattern (1 = same)


def move_back(img, matrix, size, is_mask):
    inv = cv2.invertAffineTransform(np.asarray(matrix, np.float64).reshape(2, 3))
    return cv2.warpAffine(img, inv, (size, size), flags=cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR)


def visible_area(matrix, size):
    """Pixels of the original that are still inside the augmented picture (1 pixel margin)."""
    inside = np.zeros((size, size), np.uint8); inside[2:-2, 2:-2] = 255
    return move_back(inside, matrix, size, True) > 0


def outline_error(orig_mask, aug_mask, matrix):
    """Distance in pixels between the two defect outlines (95 % of the outline is closer than this).
    An outline shows a small shift even when the defect is large; overlap would hide it."""
    size = orig_mask.shape[0]
    vis = visible_area(matrix, size)
    back = (move_back(aug_mask, matrix, size, True) > 0) & vis
    orig = (orig_mask > 0) & vis
    if not orig.any() or not back.any():
        return float("inf")
    k = np.ones((3, 3), np.uint8)
    inner = cv2.erode(vis.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def edge(m):
        m = m.astype(np.uint8)
        return (m > 0) & (cv2.erode(m, k) == 0) & inner
    a, b = edge(orig), edge(back)
    if not a.any() or not b.any():
        return 0.0 if (orig == back)[inner].mean() > 0.999 else float("inf")
    far = lambda x, y: np.percentile(cv2.distanceTransform((~y).astype(np.uint8), cv2.DIST_L2, 5)[x], 95)
    return float(max(far(a, b), far(b, a)))


def defect_match(orig_img, aug_img, orig_mask, matrix):
    """Is the original defect pattern still there? Correlation (1 = same pattern) of the moved-back
    image with the original, only inside the defect and 3 pixels around it."""
    size = orig_img.shape[0]
    use = (cv2.dilate(orig_mask, np.ones((7, 7), np.uint8)) > 0) & visible_area(matrix, size)
    if use.sum() < 10:
        return 0.0
    f = lambda x: cv2.GaussianBlur(x, (0, 0), 1.0)[use].astype(np.float32)
    a, b = f(orig_img), f(move_back(aug_img, matrix, size, False))
    a, b = (a - a.mean(0)).ravel(), (b - b.mean(0)).ravel()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def image_shift(orig_img, aug_img, matrix, mask=None):
    """Find where the moved-back image fits the original best, around the defect.
    Returns (shift in pixels, match quality)."""
    size = orig_img.shape[0]
    vis = visible_area(matrix, size)
    o = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY); b = cv2.cvtColor(move_back(aug_img, matrix, size, False), cv2.COLOR_BGR2GRAY)
    ys, xs = np.where((mask > 0) & vis) if mask is not None and ((mask > 0) & vis).any() else np.where(vis)
    pad, lo, hi = size // 12, SEARCH, size - SEARCH
    y0, y1 = max(lo, ys.min() - pad), min(hi, ys.max() + pad); x0, x1 = max(lo, xs.min() - pad), min(hi, xs.max() + pad)
    use = vis[y0:y1, x0:x1]
    patch = b[y0:y1, x0:x1].astype(np.float32)
    best, zero, at = -2.0, -2.0, (0, 0)
    p = patch[use]; p = p - p.mean(); pn = np.sqrt((p * p).sum()) + 1e-6
    for dy in range(-SEARCH, SEARCH + 1):
        for dx in range(-SEARCH, SEARCH + 1):
            q = o[y0 + dy:y1 + dy, x0 + dx:x1 + dx][use].astype(np.float32); q -= q.mean()
            s = float((p * q).sum() / (pn * (np.sqrt((q * q).sum()) + 1e-6)))
            if s > best: best, at = s, (dy, dx)
            if dy == dx == 0: zero = s
    # Plain surfaces fit almost equally well everywhere; then the zero position is accepted.
    return (0.0 if zero >= best - 0.002 else float(np.hypot(*at))), best
