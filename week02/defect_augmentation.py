"""PHASE 4 - Defect-preserving augmentation (training images only).

Geometry: flips, rotation, shift, scale and crop are combined into ONE matrix, which is applied
to the image (cubic) and to its mask (nearest-neighbour). They cannot drift apart, and the
matrix is saved so that the result can be checked afterwards.
Light and colour: Albumentations, applied to the image only.
Run alone:  python week02/defect_augmentation.py   (needs the split and processed images)
"""
import zlib

import albumentations as A
import cv2
import numpy as np
import pandas as pd

from common import (AUG_PER_DEFECT, AUG_PER_NORMAL, AUGMENTED, DATA, IMAGE_SIZE, LIGHTING, MASKS, SEED, SPLITS,
                    defect_signal, log, parallel, read_image, read_mask, save_png)

MIN_KEPT = 0.95          # share of defect pixels that must stay inside the picture
MIN_VISIBILITY = 0.75    # defect visibility compared with the original
MIN_CHANGE = 3.0         # average grey-level change needed, so an almost identical copy is not saved
MAX_TRIES = 25

# What is safe for each product. A mirrored or turned product can look like a different defect.
#             flip left-right, flip up-down, max rotation (degrees), max shift, reason
RULES = {
    "bottle":     (True,  True,  180, 0.03, "round, seen from above"),
    "cable":      (False, False, 10,  0.03, "mirroring changes the order of the coloured wires"),
    "capsule":    (False, False, 5,   0.03, "mirrored print looks like a faulty imprint"),
    "carpet":     (True,  True,  15,  0.05, "texture without a fixed direction"),
    "grid":       (True,  True,  10,  0.05, "regular texture"),
    "hazelnut":   (True,  True,  30,  0.03, "natural object in any position"),
    "leather":    (True,  True,  15,  0.05, "texture without a fixed direction"),
    "metal_nut":  (False, False, 180, 0.03, "mirroring looks like the flip defect"),
    "pill":       (False, False, 10,  0.03, "mirrored print looks like a faulty imprint"),
    "screw":      (False, False, 30,  0.03, "mirroring reverses the thread direction"),
    "tile":       (True,  True,  15,  0.05, "texture without a fixed direction"),
    "toothbrush": (True,  False, 5,   0.03, "always photographed upright"),
    "transistor": (True,  False, 3,   0.02, "position is inspected (misplaced defect)"),
    "wood":       (True,  True,  5,   0.05, "keep the grain direction"),
    "zipper":     (True,  False, 3,   0.03, "always photographed upright"),
}
# Products on a plain background: empty edges are filled by continuing the background.
# All others fill the frame, so their edges are mirrored.
PLAIN_BACKGROUND = {"bottle", "capsule", "hazelnut", "metal_nut", "pill", "screw", "toothbrush"}
DEFAULT_RULE = (False, False, 5, 0.02, "unknown product: careful settings")


def random_geometry(product, rng, size):
    """Draw random settings and return (2x3 matrix, list of what was used)."""
    lr, ud, max_rot, max_shift, _ = RULES.get(product, DEFAULT_RULE)
    c, used = (size - 1) / 2, []
    M = np.eye(3)
    if lr and rng.random() < 0.5: M = np.array([[-1, 0, size - 1], [0, 1, 0], [0, 0, 1.]]) @ M; used.append("hflip")
    if ud and rng.random() < 0.5: M = np.array([[1, 0, 0], [0, -1, size - 1], [0, 0, 1.]]) @ M; used.append("vflip")
    angle, scale = rng.uniform(-max_rot, max_rot), rng.uniform(0.92, 1.08)
    if rng.random() < 0.8:
        M = np.vstack([cv2.getRotationMatrix2D((c, c), angle, 1), [0, 0, 1]]) @ M; used.append(f"rotate({angle:.1f})")
    if rng.random() < 0.5:
        M = np.vstack([cv2.getRotationMatrix2D((c, c), 0, scale), [0, 0, 1]]) @ M; used.append(f"scale({scale:.2f})")
    if rng.random() < 0.5:
        dx, dy = rng.uniform(-max_shift, max_shift, 2) * size
        M = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]]) @ M; used.append(f"shift({dx:.0f},{dy:.0f})")
    if rng.random() < 0.3:                                      # crop 85-95 % and enlarge to full size
        k = rng.uniform(0.85, 0.95); x, y = rng.uniform(0, size * (1 - k), 2)
        M = np.array([[1 / k, 0, -x / k], [0, 1 / k, -y / k], [0, 0, 1]]) @ M; used.append(f"crop({k:.2f})")
    return M[:2], used


def apply_geometry(img, mask, M, product=""):
    """The same matrix and edge filling for both, so a repeated piece of a defect is labelled too."""
    size = img.shape[0]
    edge = cv2.BORDER_REPLICATE if product in PLAIN_BACKGROUND else cv2.BORDER_REFLECT_101
    out = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_CUBIC, borderMode=edge)
    m = None if mask is None else cv2.warpAffine(mask, M, (size, size), flags=cv2.INTER_NEAREST, borderMode=edge)
    return out, m


def defect_kept(mask, M):
    """Share of the defect pixels that are still inside the picture."""
    ys, xs = np.where(mask > 0)
    p = M @ np.vstack([xs, ys, np.ones(len(xs))])
    return float(((p >= 0) & (p <= mask.shape[0] - 1)).all(0).mean())


def light_and_colour(img, seed):
    t = A.Compose([A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.8),
                   A.RandomGamma(gamma_limit=(85, 115), p=0.5),
                   A.GaussNoise(std_range=(0.004, 0.012), p=0.4)], seed=seed, save_applied_params=True)
    r = t(image=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return cv2.cvtColor(r["image"], cv2.COLOR_RGB2BGR), [n for n, _ in r["applied_transforms"]]


def change(orig, aug):
    """Average grey-level difference between two images (0-255)."""
    return float(cv2.absdiff(orig, aug).mean())


def visibility(orig, orig_mask, aug, aug_mask):
    """Defect visibility after / before. A light blur stops added noise from counting as defect."""
    b = lambda x: cv2.GaussianBlur(x, (0, 0), 1.0)
    return defect_signal(b(aug), aug_mask) / max(defect_signal(b(orig), orig_mask), 1e-6)


def augment(img, mask, product, seed):
    """One augmented pair. Try again until the defect is kept and visible; otherwise return None."""
    rng = np.random.default_rng(seed)
    for n in range(1, MAX_TRIES + 1):
        M, used = random_geometry(product, rng, img.shape[0])
        if mask is not None and defect_kept(mask, M) < MIN_KEPT:
            continue
        a, m = apply_geometry(img, mask, M, product)
        a, light = light_and_colour(a, int(rng.integers(2 ** 31)))
        if change(img, a) < MIN_CHANGE:
            continue
        if mask is not None and visibility(img, mask, a, m) < MIN_VISIBILITY:
            continue
        return a, m, M, used + light, n
    return None


def run(partitions):
    """Augment every defective training image and an equal number of normal ones."""
    train = partitions[partitions.Partition == "train"]
    bad = train[train.Mask_Path != ""]
    good = pd.concat([g.sample(min(len(g), int((bad.Product_Category == p).sum())), random_state=SEED)
                      for p, g in train[train.Mask_Path == ""].groupby("Product_Category")])
    jobs = [(r, i) for r in bad.itertuples() for i in range(1, AUG_PER_DEFECT + 1)]
    jobs += [(r, i) for r in good.itertuples() for i in range(1, AUG_PER_NORMAL + 1)]
    log.info("Augmenting %d defective and %d normal training images -> %d new images", len(bad), len(good), len(jobs))

    def one(job):
        r, i = job
        img = read_image(LIGHTING / r.Image_Path); mask = read_mask(MASKS / r.Mask_Path) if r.Mask_Path else None
        res = augment(img, mask, r.Product_Category, zlib.crc32(f"{r.Image_ID}|{i}|{SEED}".encode()))
        if res is None:
            return dict(Source_Image_ID=r.Image_ID, Failed=True)
        a, m, M, used, tries = res
        name = f"{r.Image_ID}_aug{i}"
        ip = f"{r.Product_Category}/images/{r.Defect_Class}/{name}.png"
        mp = f"{r.Product_Category}/masks/{r.Defect_Class}/{name}_mask.png" if m is not None else ""
        save_png(AUGMENTED / ip, a)
        if mp: save_png(AUGMENTED / mp, m)
        return dict(Aug_ID=name, Source_Image_ID=r.Image_ID, Partition="train", Product_Category=r.Product_Category,
                    Defect_Class=r.Defect_Class, Class_Key=r.Class_Key, Similarity_Group_ID=r.Similarity_Group_ID, Aug_Image_Path=ip, Aug_Mask_Path=mp, Source_Image_Path=r.Image_Path,
                    Source_Mask_Path=r.Mask_Path, Transforms=" + ".join(used), Tries=tries, Failed=False,
                    **{f"M{k}": round(float(v), 8) for k, v in enumerate(M.ravel())})
    d = pd.DataFrame(parallel(one, jobs, "augmented"))
    skipped = d[d.Failed]
    if len(skipped):
        log.warning("%d versions were skipped because no safe setting was found", len(skipped))
    d = d[~d.Failed].drop(columns="Failed").reset_index(drop=True)
    d.to_csv(DATA / "processed" / "augmentation_metadata.csv", index=False)
    log.info("Saved %d augmented images; %d needed more than one try", len(d), (d.Tries > 1).sum())
    return d


if __name__ == "__main__":
    f = SPLITS / "all_partitions.csv"
    if not f.is_file():
        raise SystemExit("Run python week02/dataset_splitting.py first")
    run(pd.read_csv(f, keep_default_na=False))
