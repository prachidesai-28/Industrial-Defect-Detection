"""PHASE 8 - Comparison figures.   Run alone:  python week02/visualization.py"""
import cv2
import matplotlib
matplotlib.use("Agg")                                   # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (AUGMENTED, DATA, INTERP, INTERPOLATION, LIGHTING, MASKS, OUT, RAW, RESIZED, SEED, SPLITS, load_manifest,
                    log, read_image, read_mask)
from image_normalization import resize_image, resize_mask
from lighting_correction import METHODS

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "figure.dpi": 130})
TITLES = {"original": "Original", "hist_eq": "Histogram equalization", "clahe": "CLAHE", "gamma": "Gamma"}


def show(ax, img, title=""):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), interpolation="nearest"); ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])


def outline(img, mask, thick=3):
    c, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(img.copy(), c, -1, (0, 0, 255), thick)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); log.info("Saved %s", name)


def resize_figure(m):
    """Close-ups of the same defect at each size, so lost detail is visible."""
    picks = [("capsule", "scratch"), ("screw", "scratch_neck"), ("carpet", "metal_contamination"), ("pill", "crack")]
    fig, ax = plt.subplots(len(picks) + 1, 5, figsize=(11, 2.3 * (len(picks) + 1)))
    for row, (p, c) in enumerate(picks):
        r = m[(m.Product_Category == p) & (m.Defect_Class == c)].iloc[0]
        img, mask = read_image(RAW / r.Image_Path), read_mask(RAW / r.Mask_Path)
        ys, xs = np.where(mask > 0); s = img.shape[0]
        half = int(max(np.ptp(ys), np.ptp(xs)) * 0.7 + s * 0.03)
        cy, cx = (int(np.clip(v, half, s - half)) for v in ((ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2))
        box = np.array([cy - half, cy + half, cx - half, cx + half]) / s
        show(ax[row, 0], outline(img, mask, 4), f"{p} / {c}\nfull image, defect outlined")
        for k, size in enumerate((s, 224, 256, 512)):
            i = img if size == s else resize_image(img, size)
            a, b, d, e = (box * size).round().astype(int)
            show(ax[row, k + 1], i[a:b, d:e], f"close-up from {size}x{size}")
    r = m[(m.Product_Category == "grid") & (m.Defect_Class == "bent")].iloc[0]
    img = read_image(RAW / r.Image_Path)
    show(ax[-1, 0], img[300:620, 300:620], "grid / bent\ncentre at original size")
    for k, n in enumerate(INTERP):
        show(ax[-1, k + 1], resize_image(img, 224, n)[65:136, 65:136], f"224x224, {n}")
    ax[-1, 4].axis("off")
    fig.suptitle("Resizing: what happens to the defect", fontsize=12); fig.tight_layout(); save(fig, "image_resize_comparison.png")


def lighting_figure(m):
    picks = [("leather", "color"), ("screw", "scratch_head"), ("transistor", "damaged_case"), ("wood", "liquid"), ("zipper", "fabric_interior")]
    fig, ax = plt.subplots(len(picks), 5, figsize=(11, 2.25 * len(picks)))
    for row, (p, c) in enumerate(picks):
        r = m[(m.Product_Category == p) & (m.Defect_Class == c)].iloc[0]
        img = read_image(RESIZED / r.Image_Path)
        show(ax[row, 0], outline(img, read_mask(MASKS / r.Mask_Path), 2), f"{p} / {c}\ndefect outlined")
        for k, (n, f) in enumerate(METHODS.items(), 1):
            show(ax[row, k], f(img), TITLES[n])
    fig.suptitle("Lighting correction methods", fontsize=12); fig.tight_layout(); save(fig, "lighting_correction_comparison.png")


def augmentation_figure(meta):
    """Before and after, each with its own mask."""
    bad = meta[meta.Aug_Mask_Path != ""].groupby("Product_Category").sample(1, random_state=SEED)
    want = ["bottle", "cable", "capsule", "hazelnut", "metal_nut", "tile", "transistor", "zipper"]
    bad = bad[bad.Product_Category.isin(want)]
    fig, ax = plt.subplots(4, 8, figsize=(16, 11.4))
    for a, r in zip(ax.reshape(8, 4), bad.itertuples()):
        mask, am = read_mask(MASKS / r.Source_Mask_Path), read_mask(AUGMENTED / r.Aug_Mask_Path)
        show(a[0], read_image(LIGHTING / r.Source_Image_Path), f"{r.Class_Key}\noriginal")
        show(a[1], cv2.merge([mask] * 3), "original mask")
        show(a[2], read_image(AUGMENTED / r.Aug_Image_Path), "augmented"); show(a[3], cv2.merge([am] * 3), "augmented mask")
        t = r.Transforms.split(" + "); lines = [" + ".join(t[i:i + 2]) for i in range(0, len(t), 2)]
        a[2].set_xlabel("\n".join(lines), fontsize=7)
    fig.suptitle("Augmented training images with their masks", fontsize=14); fig.tight_layout(rect=(0, 0, 1, 0.98), h_pad=2.2); save(fig, "augmentation_samples.png")


def alignment_figure(meta):
    """Mask outline drawn on one augmented image of every product."""
    bad = meta[meta.Aug_Mask_Path != ""].groupby("Product_Category").sample(1, random_state=SEED + 1)
    fig, ax = plt.subplots(3, 5, figsize=(11, 7.8))
    for a, r in zip(ax.ravel(), bad.itertuples()):
        show(a, outline(read_image(AUGMENTED / r.Aug_Image_Path), read_mask(AUGMENTED / r.Aug_Mask_Path), 2), r.Class_Key)
    for a in ax.ravel()[len(bad):]: a.axis("off")
    fig.suptitle("Mask outline (red) on augmented images", fontsize=12); fig.tight_layout(); save(fig, "mask_alignment_verification.png")


def split_figure(t):
    parts, colors = ["train", "validation", "test"], ["#1F3A5F", "#4C8DAE", "#E0A030"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1, 1.7]))
    c = pd.crosstab(t.Partition, t.Defect_Class.eq("normal")).loc[parts]
    x = np.arange(3)
    for k, (col, name, color) in enumerate([(True, "Normal", "#8FA3B5"), (False, "Defective", "#C4512D")]):
        a.bar_label(a.bar(x + (k - 0.5) * 0.38, c[col], 0.36, label=name, color=color), fmt="{:,.0f}", padding=2)
    a.set_xticks(x, [p.capitalize() for p in parts]); a.set_ylabel("Images"); a.legend(frameon=False); a.set_title("Images in each partition")
    s = pd.crosstab(t.Product_Category, t.Partition, normalize="index")[parts] * 100
    left = np.zeros(len(s))
    for p, col in zip(parts, colors):
        b.barh(s.index, s[p], left=left, color=col, label=p.capitalize(), edgecolor="white"); left += s[p].to_numpy()
    b.invert_yaxis(); b.set_xlim(0, 100); b.set_xlabel("Share of images (%)"); b.set_title("Share of each product by partition", pad=24)
    b.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
    for z in (a, b): z.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); save(fig, "dataset_split_distribution.png")


def run(manifest, meta, partitions):
    resize_figure(manifest); lighting_figure(manifest); augmentation_figure(meta); alignment_figure(meta); split_figure(partitions)


if __name__ == "__main__":
    run(load_manifest(), pd.read_csv(DATA / "processed" / "augmentation_metadata.csv", keep_default_na=False),
        pd.read_csv(SPLITS / "all_partitions.csv", keep_default_na=False))
