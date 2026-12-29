"""PHASE 2 - Resize images and masks to one size, and compare the options.

Images use the chosen interpolation; masks always use nearest-neighbour, so they stay 0/255.
Run alone:  python week02/image_normalization.py
"""
import cv2
import numpy as np
import pandas as pd

from common import (IMAGE_SIZE, INTERP, INTERPOLATION, MASKS, OUT, RAW, RESIZED, SEED, SIZES, load_manifest, log,
                    parallel, read_image, read_mask, save_png, ssim)


def pad_to_square(img, is_mask=False):
    """Pad a non-square image so that resizing never stretches it. (MVTec AD is already square.)"""
    h, w = img.shape[:2]
    if h == w:
        return img
    s = max(h, w); t, l = (s - h) // 2, (s - w) // 2
    mode = cv2.BORDER_CONSTANT if is_mask else cv2.BORDER_REPLICATE
    return cv2.copyMakeBorder(img, t, s - h - t, l, s - w - l, mode, value=0)


def resize_image(img, size=IMAGE_SIZE, interpolation=INTERPOLATION):
    return cv2.resize(pad_to_square(img), (size, size), interpolation=INTERP[interpolation])


def resize_mask(mask, size=IMAGE_SIZE):
    return cv2.resize(pad_to_square(mask, True), (size, size), interpolation=cv2.INTER_NEAREST)


def compare_sizes(manifest):
    """For every defective image: how much of the defect is left at each size?"""
    bad = manifest[manifest.Mask_Path != ""]

    def one(r):
        m = read_mask(RAW / r.Mask_Path)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        rows = []
        for size in (m.shape[0], *SIZES):
            s = m if size == m.shape[0] else resize_mask(m, size)
            lost = 0
            if n > 1 and size != m.shape[0]:
                small = cv2.resize(lab.astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST)
                lost = n - 1 - len(np.setdiff1d(np.unique(small), [0]))
            ys, xs = np.where(s > 0)
            narrow = min(np.ptp(ys), np.ptp(xs)) + 1 if len(ys) else 0
            rows.append(dict(Image_ID=r.Image_ID, Setting="original" if size == m.shape[0] else f"{size}x{size}",
                             Defect_Pixels=int((s > 0).sum()), Box_Short_Side=int(narrow), Regions=n - 1, Regions_Lost=lost))
        return rows
    d = pd.DataFrame([x for rows in parallel(one, bad.itertuples()) for x in rows])
    g = d.groupby("Setting", sort=False)
    return d, pd.DataFrame({
        "Median_Defect_Pixels": g.Defect_Pixels.median(), "Smallest_Defect_Pixels": g.Defect_Pixels.min(),
        "Images_Defect_Vanished": g.Defect_Pixels.apply(lambda s: int((s == 0).sum())),
        "Images_Defect_Under_16px_Wide": g.Box_Short_Side.apply(lambda s: int((s < 16).sum())),
        "Separate_Regions": g.Regions.sum(), "Regions_Lost": g.Regions_Lost.sum()}).reset_index()


def compare_interpolation(manifest, per_class=3):
    """Shrink, enlarge back, and measure the detail lost (whole image and defect area)."""
    bad = manifest[manifest.Mask_Path != ""].groupby("Class_Key").sample(per_class, random_state=SEED)

    def one(r):
        img, mask = read_image(RAW / r.Image_Path), read_mask(RAW / r.Mask_Path) > 0
        img, h, rows = pad_to_square(img), max(mask.shape), []
        for size in SIZES:
            for name in INTERP:
                back = cv2.resize(resize_image(img, size, name), (h, h), interpolation=cv2.INTER_CUBIC)
                e = (back.astype(np.float32) - img) ** 2
                psnr = lambda x: 10 * np.log10(255 ** 2 / max(float(x.mean()), 1e-6))
                rows.append((f"{size}x{size}", name, psnr(e), psnr(e[mask]), ssim(img, back)))
        return rows
    d = pd.DataFrame([x for rows in parallel(one, bad.itertuples()) for x in rows],
                     columns=["Setting", "Interpolation", "PSNR_dB", "Defect_PSNR_dB", "SSIM"])
    return d.groupby(["Setting", "Interpolation"], sort=False).mean().round(4).reset_index(), len(bad)


def process_all(manifest):
    """Save every image and mask at IMAGE_SIZE. Folder layout matches the Week 01 dataset."""
    def one(r):
        save_png(RESIZED / r.Image_Path, resize_image(read_image(RAW / r.Image_Path)))
        if r.Mask_Path:
            save_png(MASKS / r.Mask_Path, resize_mask(read_mask(RAW / r.Mask_Path)))
    parallel(one, manifest.itertuples(), "resized")
    log.info("Resized %d images and %d masks to %dx%d", len(manifest), (manifest.Mask_Path != "").sum(), IMAGE_SIZE, IMAGE_SIZE)


def compare(manifest):
    log.info("Comparing image sizes and interpolation methods")
    detail, sizes = compare_sizes(manifest)
    interp, n = compare_interpolation(manifest)
    detail.to_csv(OUT / "resize_defect_detail.csv", index=False)
    sizes.to_csv(OUT / "resize_size_comparison.csv", index=False)
    interp.to_csv(OUT / "resize_interpolation_comparison.csv", index=False)
    log.info("Sizes:\n%s", sizes.to_string(index=False)); log.info("Interpolation (%d images):\n%s", n, interp.to_string(index=False))
    return sizes, interp


if __name__ == "__main__":
    man = load_manifest(); compare(man); process_all(man)
