"""REVIEW FIX - Batch-disjoint splitting, ready for the day real batch IDs are available.

MVTec AD has none, so this method is NOT used for the current partitions.

With real data:
  1. Make a CSV with the columns Image_ID and Manufacturing_Batch_ID, from factory records.
  2. python week02/batch_splitting.py --batch-file my_batches.csv      (split and report only)
     or put the IDs in the Batch_ID column of week01_output/image_manifest_extended.csv and
     run python week02/main.py, which then uses this method by itself.
Try the method on made-up TEST batches (nothing is saved):
     python week02/batch_splitting.py --demo
"""
import argparse
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from common import REVIEW, SEED, load_manifest, log

PARTS = ("train", "validation", "test")
NOT_PROVIDED = "Not Provided"
NOT_A_BATCH = re.compile(r"^(SIM_\d+|not provided|unknown|n/?a|nan|none|)$", re.I)


def extract_batch_ids(manifest, batch_file):
    """STEP 1 - Read real batch IDs. Stops if any are missing, unknown or similarity-group IDs."""
    b = pd.read_csv(batch_file, dtype=str, keep_default_na=False)
    if not {"Image_ID", "Manufacturing_Batch_ID"} <= set(b.columns):
        raise ValueError("The batch file needs the columns Image_ID and Manufacturing_Batch_ID")
    if b.Image_ID.duplicated().any():
        raise ValueError("The batch file lists some images more than once")
    m = manifest.drop(columns="Batch_ID").merge(b[["Image_ID", "Manufacturing_Batch_ID"]], on="Image_ID", how="left")
    m["Batch_ID"] = m.pop("Manufacturing_Batch_ID").fillna("").str.strip()
    check_batch_ids(m)
    return m


def check_batch_ids(m):
    ids = m.Batch_ID.astype(str).str.strip()
    if ids.str.match(r"^SIM_\d+$").any():
        raise ValueError("Similarity-group IDs (SIM_...) are not manufacturing batch IDs and cannot be used here")
    bad = ids.map(lambda x: bool(NOT_A_BATCH.match(x)))
    if bad.any():
        raise ValueError(f"{int(bad.sum())} of {len(m)} images have no real batch ID. A batch-disjoint split needs all of them.")
    if m.Batch_ID.nunique() < 3:
        raise ValueError("At least 3 batches are needed for train, validation and test")


def inseparable_units(m):
    """STEP 3 - All images of a batch stay together. If look-alike images link two batches,
    both batches stay together too, so neither kind of leakage is possible."""
    parent = {b: b for b in m.Batch_ID.unique()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    if "Similarity_Group_ID" in m:
        for batches in m.groupby("Similarity_Group_ID").Batch_ID.unique():
            for b in batches[1:]:
                parent[find(b)] = find(batches[0])
    return m.Batch_ID.map(find)


def batch_disjoint_split(m, tries=300, seed=SEED):
    """STEPS 2, 4, 5 - Give every batch to exactly one partition with GroupShuffleSplit.

    GroupShuffleSplit does not balance classes, so many random allocations are tried. The one
    closest to 70/15/15 overall and for every product and defect class is kept."""
    check_batch_ids(m)
    m, units = m.copy(), inseparable_units(m)
    if units.nunique() < 3:
        raise ValueError("Look-alike images connect the batches into fewer than 3 separate units, so 3 partitions are not possible")
    u, cls = units.to_numpy(), pd.factorize(m.Class_Key)[0]
    total = np.bincount(cls); target, best = np.array([0.70, 0.15, 0.15]), (np.inf, None)
    outer = GroupShuffleSplit(n_splits=tries, train_size=0.70, random_state=seed)
    for k, (train, rest) in enumerate(outer.split(m, cls, u)):
        if len(np.unique(u[rest])) < 2:
            continue
        a, b = next(GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=seed + k).split(rest, cls[rest], u[rest]))
        part = np.zeros(len(m), int); part[rest[a]], part[rest[b]] = 1, 2
        share = np.stack([np.bincount(cls[part == p], minlength=len(total)) for p in range(3)], 1) / total[:, None]
        score = 10 * np.abs(np.bincount(part, minlength=3) / len(m) - target).sum() + np.abs(share - target).mean() + (share == 0).mean()
        if score < best[0]:
            best = (score, part)
    if best[1] is None:
        raise ValueError("No valid allocation was found; there are too few batches")
    m["Partition"] = np.array(PARTS)[best[1]]
    return m


def batch_leakage_report(m):
    """STEPS 6 and 7 - One line per batch, plus the overall result in the first line."""
    g = m.groupby("Batch_ID")
    r = pd.DataFrame(dict(Images=g.size(), Partitions_Found=g.Partition.nunique(), Partition=g.Partition.agg(lambda s: " + ".join(sorted(set(s)))))).reset_index()
    r["Status"] = np.where(r.Partitions_Found == 1, "PASS", "FAIL")
    leaks = int((r.Partitions_Found > 1).sum())
    top = pd.DataFrame([dict(Batch_ID="ALL BATCHES", Images=len(m), Partitions_Found="", Partition=f"{leaks} batches in more than one partition", Status="FAIL" if leaks else "PASS")])
    return pd.concat([top, r], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch-file", help="CSV with real batch IDs")
    ap.add_argument("--demo", action="store_true", help="show the method with made-up TEST batches; saves nothing")
    o = ap.parse_args()
    m = load_manifest()
    f = REVIEW / "similarity_groups_by_image.csv"
    if f.is_file():
        m = m.merge(pd.read_csv(f)[["Image_ID", "Similarity_Group_ID"]], on="Image_ID", how="left")
    if o.demo:
        log.info("DEMO with made-up TEST batches. These are not real batches and nothing is saved.")
        m["Batch_ID"] = [f"TEST-BATCH-{i // 20:03d}" for i in range(len(m))]
        if "Similarity_Group_ID" in m:                # a repeat photo would come from the same batch
            m["Batch_ID"] = m.groupby("Similarity_Group_ID").Batch_ID.transform("first")
    elif o.batch_file:
        m = extract_batch_ids(m, o.batch_file)
    elif (m.Batch_ID == NOT_PROVIDED).all():
        log.info("This dataset has no manufacturing batch IDs, so a batch-disjoint split is not possible. Use --batch-file or --demo.")
        return 0
    s = batch_disjoint_split(m); r = batch_leakage_report(s)
    log.info("Images: %s", s.Partition.value_counts(normalize=True).mul(100).round(1).to_dict())
    log.info("%d batches. %s: %s", s.Batch_ID.nunique(), r.Status[0], r.Partition[0])
    if o.batch_file:
        s[["Image_ID", "Batch_ID", "Class_Key", "Partition"]].to_csv(REVIEW / "batch_disjoint_partitions.csv", index=False)
        r.to_csv(REVIEW / "batch_leakage_verification_report.csv", index=False)
        log.info("Saved batch_disjoint_partitions.csv and batch_leakage_verification_report.csv in review_output")
    return int((r.Status == "FAIL").any())


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as err:
        sys.exit(f"Stopped: {err}")
