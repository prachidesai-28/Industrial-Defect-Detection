"""PHASE 3 - Lighting correction methods and a measured comparison.

Every method changes brightness only (the L channel of Lab), so colour defects keep their hue.
Run alone:  python week02/lighting_correction.py
"""
import cv2
import numpy as np
import pandas as pd

from common import (DATA, IMAGE_SIZE, INTERPOLATION, LIGHTING, LIGHTING_METHOD, MASKS, OUT, RESIZED, SEED,
                    contrast_to_noise, load_manifest, log, parallel, read_image, read_mask, save_png, ssim)

CLAHE_CLIP, CLAHE_GRID = 1.5, 8
GAMMA_TARGET, GAMMA_LIMITS = 0.5, (0.67, 1.5)       # aim for mid brightness, within safe limits


def _on_lightness(img, fn):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = fn(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def original(img): return img


def histogram_equalization(img): return _on_lightness(img, cv2.equalizeHist)


def clahe(img, clip=CLAHE_CLIP, grid=CLAHE_GRID):
    # A new CLAHE object each time, because one object cannot be shared between threads.
    return _on_lightness(img, cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply)


def choose_gamma(img):
    mean = np.clip(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].mean() / 255, 0.02, 0.98)
    return float(np.clip(np.log(GAMMA_TARGET) / np.log(mean), *GAMMA_LIMITS))


def gamma_correction(img, gamma=None):
    g = gamma or choose_gamma(img)
    table = (np.linspace(0, 1, 256) ** g * 255).round().astype(np.uint8)
    return _on_lightness(img, lambda l: cv2.LUT(l, table))


METHODS = {"original": original, "hist_eq": histogram_equalization, "clahe": clahe, "gamma": gamma_correction}


def measure(img, ref, mask=None):
    l = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    r = dict(Mean_Brightness=l.mean(), Contrast=l.std(), Clipped_Percent=100 * ((l <= 2) | (l >= 253)).mean(),
             Noise=float(np.median(np.abs(l - cv2.GaussianBlur(l, (0, 0), 1.5)))), SSIM_To_Original=ssim(img, ref))
    if mask is not None:
        r["Defect_CNR"] = contrast_to_noise(img, mask)
    return r


def compare(manifest):
    """Measure each method on every defective image, plus the same number of normal images."""
    log.info("Comparing lighting correction methods")
    bad = manifest[manifest.Mask_Path != ""]
    good = manifest[manifest.Mask_Path == ""].sample(len(bad), random_state=SEED)

    def one(r):
        img = read_image(RESIZED / r.Image_Path)
        mask = read_mask(MASKS / r.Mask_Path) if r.Mask_Path else None
        return [dict(Image_ID=r.Image_ID, Product_Category=r.Product_Category, Defect_Class=r.Defect_Class,
                     Method=n, **measure(f(img), img, mask)) for n, f in METHODS.items()]
    d = pd.DataFrame([x for rows in parallel(one, pd.concat([bad, good]).itertuples(), "lighting") for x in rows])
    base = d[d.Method == "original"].set_index("Image_ID").Defect_CNR
    # The small constant stops almost invisible defects from producing huge ratios.
    d["CNR_Ratio"] = (d.Defect_CNR + 0.05) / (d.Image_ID.map(base) + 0.05)
    d.round(4).to_csv(OUT / "lighting_detail.csv", index=False)
    rows = []
    for name, g in d.groupby("Method", sort=False):
        b, n = g[g.Defect_Class != "normal"], g[g.Defect_Class == "normal"]
        rows.append(dict(Method=name, Mean_Brightness=g.Mean_Brightness.mean(),
                         Brightness_Variation=n.groupby("Product_Category").Mean_Brightness.std().mean(),
                         Contrast=g.Contrast.mean(), Clipped_Percent=g.Clipped_Percent.mean(), Noise=g.Noise.mean(),
                         SSIM_To_Original=g.SSIM_To_Original.mean(), Median_Defect_CNR=b.Defect_CNR.median(),
                         Median_CNR_Ratio=b.CNR_Ratio.median(), Defects_Weakened_Percent=100 * (b.CNR_Ratio < 0.8).mean(),
                         Defects_Strengthened_Percent=100 * (b.CNR_Ratio > 1.25).mean()))
    s = pd.DataFrame(rows).round(3)
    s.to_csv(OUT / "lighting_comparison.csv", index=False)
    log.info("Lighting:\n%s", s.to_string(index=False))
    return s, d


def process_all(manifest, method=None):
    """Save the lighting-corrected version of every resized image, plus one metadata row per image."""
    method = method or LIGHTING_METHOD

    def one(r):
        img = read_image(RESIZED / r.Image_Path)
        out = METHODS[method](img)
        save_png(LIGHTING / r.Image_Path, out)
        light = lambda x: round(float(cv2.cvtColor(x, cv2.COLOR_BGR2LAB)[..., 0].mean()), 2)
        return dict(Image_ID=r.Image_ID, Product_Category=r.Product_Category, Defect_Class=r.Defect_Class, Batch_ID=r.Batch_ID,
                    Original_Width=r.Width, Original_Height=r.Height, New_Width=img.shape[1], New_Height=img.shape[0],
                    Image_Interpolation=INTERPOLATION, Mask_Interpolation="nearest" if r.Mask_Path else "",
                    Lighting_Method=method, Gamma=round(choose_gamma(img), 3) if method == "gamma" else "",
                    Brightness_Before=light(img), Brightness_After=light(out), Image_Path=r.Image_Path, Mask_Path=r.Mask_Path)
    d = pd.DataFrame(parallel(one, manifest.itertuples(), "lighting saved"))
    d.to_csv(DATA / "processed" / "preprocessing_metadata.csv", index=False)
    g = d.groupby("Product_Category")
    s = pd.DataFrame(dict(Images=g.size(), Original_Size=g.Original_Width.first().astype(str) + "x" + g.Original_Height.first().astype(str),
                          New_Size=f"{IMAGE_SIZE}x{IMAGE_SIZE}", Masks_Resized=g.Mask_Path.apply(lambda x: int((x != "").sum())),
                          Lighting_Method=method, Mean_Brightness_Before=g.Brightness_Before.mean().round(1), Mean_Brightness_After=g.Brightness_After.mean().round(1),
                          Brightness_Std_Before=g.Brightness_Before.std().round(2), Brightness_Std_After=g.Brightness_After.std().round(2)))
    if method == "gamma":
        s["Median_Gamma"] = g.Gamma.median()
    s.reset_index().to_csv(OUT / "preprocessing_summary.csv", index=False)
    log.info("Saved %d images corrected with: %s", len(manifest), method)
    return d


if __name__ == "__main__":
    man = load_manifest(); compare(man); process_all(man)
