#!/usr/bin/env python3
"""Check a finished Week 02 run by opening the real files.   python verify_week02.py"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT, PROC, SPLITS = ROOT / "week02_output", ROOT / "data" / "processed", ROOT / "data" / "splits"
failed = 0


def check(name, good, detail=""):
    global failed
    failed += not good
    print(f"[{'PASS' if good else 'FAIL'}] {name}: {detail}", flush=True)


def stop(msg):
    sys.exit(f"\n{msg}\nYou are checking this folder: {ROOT}")


def opens(p, size, mask=False):
    """True if the file opens completely, has the right size and (for masks) is only 0/255."""
    try:
        with Image.open(p) as im:
            im.load()
            return im.size == (size, size) and (not mask or (im.getextrema()[1] == 255 and set(np.unique(np.asarray(im))) <= {0, 255}))
    except (OSError, ValueError):
        return False


def main():
    if not (ROOT / "week02" / "main.py").is_file():
        stop("The week02 folder is not here. Unzip week02_update.zip into your Week 01 project folder.")
    files = ["image_resize_comparison.png", "lighting_correction_comparison.png", "augmentation_samples.png", "mask_alignment_verification.png",
             "dataset_split_distribution.png", "preprocessing_summary.csv", "augmentation_verification.csv", "batch_split_verification.csv",
             "week02_final_report.pdf"]
    need = [OUT / f for f in files] + [SPLITS / "all_partitions.csv", SPLITS / "train" / "train_with_augmented.csv",
                                       PROC / "augmentation_metadata.csv", PROC / "preprocessing_metadata.csv"]
    missing = [p.relative_to(ROOT).as_posix() for p in need if not p.is_file() or p.stat().st_size == 0]
    if missing:
        stop("Week 02 has not finished. Missing: " + ", ".join(missing[:4]) + "\nRun:  python week02/main.py")
    rd = lambda p: pd.read_csv(p, keep_default_na=False)
    parts, train = rd(SPLITS / "all_partitions.csv"), rd(SPLITS / "train" / "train_with_augmented.csv")
    meta, ver, batch = rd(PROC / "augmentation_metadata.csv"), rd(OUT / "augmentation_verification.csv"), rd(OUT / "batch_split_verification.csv")
    size = int(rd(PROC / "preprocessing_metadata.csv").New_Width.iloc[0])

    check("Deliverables", True, f"all {len(files)} files present")
    check("Images from Week 01", len(parts) == 5354, len(parts))
    print("Opening every processed image and mask (this takes a few minutes)...", flush=True)
    masks = parts[parts.Mask_Path != ""].Mask_Path
    jobs = [("Resized images", [PROC / "resized" / p for p in parts.Image_Path], False),
            ("Lighting-corrected images", [PROC / "lighting_corrected" / p for p in parts.Image_Path], False),
            ("Resized masks", [PROC / "masks" / p for p in masks], True),
            ("Augmented images", [PROC / "augmented" / p for p in meta.Aug_Image_Path], False),
            ("Augmented masks", [PROC / "augmented" / p for p in meta.Aug_Mask_Path if p], True)]
    with ThreadPoolExecutor(8) as ex:
        for name, paths, is_mask in jobs:
            good = sum(ex.map(lambda p: opens(p, size, is_mask), paths))
            check(name, good == len(paths), f"{good} of {len(paths)} open correctly at {size}x{size}" + (", only 0/255" if is_mask else ""))

    n_ok = int((ver.Status == "PASS").sum())
    check("Augmentation checks", len(ver) == len(meta) and n_ok >= 0.99 * len(ver), f"{n_ok} of {len(ver)} passed")
    bad = set(ver[ver.Status != "PASS"].Aug_ID)
    check("Failed augmentations left out of training", not bad & set(train.Image_ID), f"{len(bad)} left out")
    sets = {p: rd(SPLITS / p / f"{p}.csv") for p in ("train", "validation", "test")}
    ids = [i for d in sets.values() for i in d.Image_ID]
    check("Every image is in exactly one partition", len(ids) == len(set(ids)) == len(parts), " / ".join(f"{k} {len(d)}" for k, d in sets.items()))
    held = set(sets["validation"].Image_ID) | set(sets["test"].Image_ID)
    leak = int(train.Source_Image_ID.isin(held).sum())
    check("Validation or test images used in training", leak == 0, leak)
    sim = parts[parts.Similarity_Group != ""].groupby("Similarity_Group").Partition.nunique()
    check("Look-alike groups split across partitions", not (sim > 1).any(), int((sim > 1).sum()))
    lost = sum(not (ROOT / p).is_file() for c in ("Image_File", "Mask_File") for p in train[c] if p)
    check("Files listed for training exist", lost == 0, f"{len(train)} training images, {lost} files missing")
    row = batch[batch.Check.str.startswith("Batches found")].iloc[0]
    if row.Status == "NOT VERIFIABLE":
        print("[INFO] Batch-disjoint split: cannot be verified, because the dataset has no batch IDs")
    else:
        check("Batches in more than one partition", row.Status != "FAIL", row.Result)

    # One augmented image per product with its mask in red
    rows, T = meta[meta.Aug_Mask_Path != ""].groupby("Product_Category").first().reset_index(), 240
    sheet = Image.new("RGB", (5 * T, -(-len(rows) // 5) * (T + 20)), "white"); d = ImageDraw.Draw(sheet)
    for n, r in enumerate(rows.itertuples()):
        i, m = PROC / "augmented" / r.Aug_Image_Path, PROC / "augmented" / r.Aug_Mask_Path
        if not (opens(i, size) and m.is_file()): continue
        im = Image.open(i).convert("RGB").resize((T - 8, T - 8))
        mk = Image.open(m).convert("L").resize(im.size).point(lambda v: 110 if v else 0)
        im.paste(Image.new("RGB", im.size, (255, 0, 0)), (0, 0), mk)
        x, y = n % 5 * T, n // 5 * (T + 20)
        d.text((x + 4, y + 3), r.Class_Key, fill="black"); sheet.paste(im, (x + 4, y + 18))
    sheet.save(OUT / "week02_verification_preview.png")
    print("Preview saved: week02_output/week02_verification_preview.png (red = mask on the augmented image)")
    print("\nALL WEEK 02 CHECKS PASSED" if not failed else f"\n{failed} CHECK(S) FAILED")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
