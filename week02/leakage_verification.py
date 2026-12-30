"""REVIEW FIX - Independent leakage check.

It reads the saved CSV files and the image files again, instead of trusting the split code.
Run alone:  python week02/leakage_verification.py
"""
import hashlib
import sys

import cv2
import numpy as np
import pandas as pd

from common import AUGMENTED, DATA, LIGHTING, MASKS, OUT, PROJECT, RAW, RESIZED, REVIEW, SPLITS, WEEK01, log, parallel, read_image
from similarity_analysis import PHASH_NEAR_IDENTICAL, make_groups, phash

PARTS = ("train", "validation", "test")


def crossing(pairs, part):
    """Number of linked pairs whose two images are in different partitions."""
    return int((pairs.Image_ID_A.map(part) != pairs.Image_ID_B.map(part)).sum())


def previous_split_leaks(linked):
    """The same test on the split used before the review, for comparison."""
    f = REVIEW / "previous_partitions.csv"
    if not f.is_file():
        return None
    return crossing(linked, pd.read_csv(f).set_index("Image_ID").Partition)


def run():
    rd = lambda p: pd.read_csv(p, keep_default_na=False)
    all_, man = rd(SPLITS / "all_partitions.csv"), rd(WEEK01 / "image_manifest_extended.csv")
    files = {p: rd(SPLITS / p / f"{p}.csv") for p in PARTS}
    pairs, groups = rd(REVIEW / "similarity_analysis.csv"), rd(REVIEW / "similarity_groups_by_image.csv")
    linked, part = pairs[pairs.Linked == "Yes"], all_.set_index("Image_ID").Partition
    rows = []

    def add(area, check, count, status=None, note=""):
        rows.append(dict(Area=area, Check=check, Problems_Found=count, Status=status or ("PASS" if count == 0 else "FAIL"), Note=note))

    ids = pd.concat([d.Image_ID for d in files.values()])
    add("Partitions", "Images missing from the partitions, listed twice, or unknown", len(set(man.Image_ID) ^ set(ids)) + int(ids.duplicated().sum()), note=f"{len(man):,} images checked")
    add("Partitions", "Partition files that disagree with all_partitions.csv", sum(int((d.Image_ID.map(part) != p).sum()) for p, d in files.items()))
    real = all_[all_.Batch_ID != "Not Provided"]
    if len(real):
        n = int((real.groupby("Batch_ID").Partition.nunique() > 1).sum())
        add("Manufacturing batches", "Batches in more than one partition", n, note=f"{real.Batch_ID.nunique()} batches")
    else:
        add("Manufacturing batches", "Batches in more than one partition", "Not tested", "NOT VERIFIABLE", "The dataset has no manufacturing batch IDs")

    n = int((all_.groupby("Similarity_Group_ID").Partition.nunique() > 1).sum())
    add("Similarity groups", "Similarity groups in more than one partition", n, note=f"{(all_.Similarity_Group_ID.value_counts() > 1).sum()} groups with 2 or more images")
    add("Similarity groups", "Linked look-alike pairs separated across partitions", crossing(linked, part), note=f"{len(linked)} linked pairs")
    again = make_groups(groups.Image_ID, linked)                          # rebuild from the pair list
    a = groups.set_index("Image_ID").Similarity_Group_ID; b = again.set_index("Image_ID").Similarity_Group_ID.reindex(a.index)
    n = int((a.groupby(b).nunique() > 1).sum() + (b.groupby(a).nunique() > 1).sum())
    add("Similarity groups", "Groups that differ when rebuilt from the pair list", n)
    add("Similarity groups", "Images whose group differs between files", int((all_.set_index("Image_ID").Similarity_Group_ID.reindex(a.index) != a).sum()))

    log.info("Reading every original image again")
    raw = parallel(lambda p: hashlib.sha256(read_image(RAW / p).tobytes()).hexdigest() if (RAW / p).is_file() else "missing " + p, all_.Image_Path, "originals read")
    all_["_px"] = raw
    add("Duplicates", "Exact duplicate images across partitions", int((all_.groupby("_px").Partition.nunique() > 1).sum()),
        note=f"{int(all_._px.duplicated(keep=False).sum())} exact duplicates in the dataset (decoded pixels compared)")
    H = np.stack(parallel(lambda p: phash(cv2.cvtColor(read_image(RESIZED / p), cv2.COLOR_BGR2GRAY)), all_.Image_Path)).astype(np.int16)
    n = 0
    for _, g in all_.groupby("Product_Category"):
        h, q = H[g.index], g.Partition.to_numpy()
        d = h.sum(1)[:, None] + h.sum(1)[None] - 2 * (h @ h.T.astype(np.int32))
        i, j = np.where(np.triu(d <= PHASH_NEAR_IDENTICAL, 1)); n += int((q[i] != q[j]).sum())
    add("Duplicates", f"pHash near-identical pairs (distance up to {PHASH_NEAR_IDENTICAL}) across partitions", n, note="pHash calculated again from the images")

    n = sum(not (RAW / p).is_file() for c in ("Image_Path", "Mask_Path") for p in all_[c] if p)
    n += sum(not (d / p).is_file() for d in (RESIZED, LIGHTING) for p in all_.Image_Path) + sum(not (MASKS / p).is_file() for p in all_.Mask_Path if p)
    add("File references", "Image or mask paths that do not exist", n)

    meta, train = rd(DATA / "processed" / "augmentation_metadata.csv"), rd(SPLITS / "train" / "train_with_augmented.csv")
    add("Augmented images", "Made from a validation or test image", int((meta.Source_Image_ID.map(part) != "train").sum()), note=f"{len(meta):,} augmented images")
    add("Augmented images", "Not in the same similarity group as the parent image", int((meta.Similarity_Group_ID != meta.Source_Image_ID.map(a)).sum()))
    add("Augmented images", "Parents whose versions are in more than one partition", int((meta.groupby("Source_Image_ID").Partition.nunique() > 1).sum()))
    held = set(all_[all_.Partition != "train"].Similarity_Group_ID)
    add("Augmented images", "Training rows whose similarity group is also in validation or test", int(train.Source_Image_ID.map(a).isin(held).sum()), note=f"{len(train):,} training rows")
    n = sum(not (PROJECT / p).is_file() for c in ("Image_File", "Mask_File") for p in train[c] if p) + sum(not (AUGMENTED / p).is_file() for p in meta.Aug_Image_Path)
    add("Augmented images", "Listed training files that do not exist", n)
    ver = rd(OUT / "augmentation_verification.csv"); bad = set(ver[ver.Status != "PASS"].Aug_ID)
    masked = ver[ver.Mask_Aligned.astype(str) != "Not applicable"]
    add("Augmented images", "Masks out of line with their image", int((masked.Mask_Aligned.astype(str) != "True").sum()), note=f"{len(masked):,} masks checked")
    add("Augmented images", "Images that failed a check but are used for training", len(bad & set(train.Image_ID)), note=f"{len(bad)} failed and left out")

    ct = pd.crosstab(all_.Class_Key, all_.Partition).reindex(columns=PARTS, fill_value=0)
    add("Balance", "Product and class combinations missing from a partition", int((ct == 0).any(axis=1).sum()), note=f"{len(ct)} combinations; see similarity_split_report.csv")
    old = previous_split_leaks(linked)
    if old is not None:
        add("Comparison", "Linked pairs separated by the split used BEFORE the review", old, "INFO", "Same pairs, previous partitions")
    r = pd.DataFrame(rows); r.to_csv(REVIEW / "leakage_verification_report.csv", index=False)
    log.info("Leakage check:\n%s", r.to_string(index=False))
    return r


if __name__ == "__main__":
    sys.exit(int((run().Status == "FAIL").any()))
