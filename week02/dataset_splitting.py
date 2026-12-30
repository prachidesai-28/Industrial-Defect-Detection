"""PHASE 6 (updated after review) - Train / validation / test partitions (70 / 15 / 15).

  * Real batch IDs in the manifest      -> batch_splitting.py is used (batch-disjoint).
  * No batch IDs (MVTec AD, today)      -> similarity-group splitting: images that look alike
                                           stay in one partition. This is not batch-disjoint.
Run alone:  python week02/dataset_splitting.py     (after similarity_analysis.py)
"""
import numpy as np
import pandas as pd

import batch_splitting
from common import OUT, REVIEW, SEED, SPLITS, load_manifest, log

PARTS, SHARE = ("train", "validation", "test"), np.array([0.70, 0.15, 0.15])


def target_counts(n):
    """Whole-number 70/15/15 targets, with at least one image in each part when n >= 3."""
    v = max(1, round(n * 0.15)) if n >= 3 else 0
    return np.array([n - 2 * v, v, v])


def group_split(m, group_col="Similarity_Group_ID", seed=SEED):
    """Group-aware, stratified split. Groups with several images are placed first, largest first,
    where their classes are most needed. Single images then fill each class up to its target."""
    rng, m = np.random.default_rng(seed), m.copy()
    want = {k: target_counts(n) for k, n in m.Class_Key.value_counts().items()}
    have = {k: np.zeros(3, int) for k in want}
    size, part = m[group_col].value_counts(), {}
    members = dict(tuple(m.groupby(group_col).Class_Key))
    for g in sorted(size[size > 1].index, key=lambda x: (-size[x], x)):
        counts = members[g].value_counts()
        p = int(np.argmax(sum(n * (want[k] - have[k]) / want[k].clip(1) for k, n in counts.items())))
        part[g] = p
        for k, n in counts.items():
            have[k][p] += n
    for k, g in m[~m[group_col].isin(part)].groupby("Class_Key"):
        ids = rng.permutation(g[group_col].to_numpy())
        need = (want[k] - have[k]).clip(0)
        need[0] += len(ids) - need.sum()                             # any difference goes to train
        while need[0] < 0:
            need[int(np.argmax(need))] -= 1; need[0] += 1
        part.update({i: int(p) for i, p in zip(ids, np.repeat([0, 1, 2], need))})
    m["Partition"] = m[group_col].map(part).map(dict(enumerate(PARTS)))
    return m


def verify(m):
    """Short check of the finished split. leakage_verification.py does the full one."""
    rows = []

    def add(check, result, status, note=""):
        rows.append(dict(Check=check, Result=result, Status=status, Note=note))
    real = m[m.Batch_ID != batch_splitting.NOT_PROVIDED]
    add("Real manufacturing batch IDs in the dataset", real.Batch_ID.nunique(), "INFO" if len(real) else "NOT AVAILABLE",
        "" if len(real) else "MVTec AD publishes no batch information")
    if len(real):
        n = int((real.groupby("Batch_ID").Partition.nunique() > 1).sum())
        add("Batches found in more than one partition", n, "FAIL" if n else "PASS")
    else:
        add("Batches found in more than one partition", "Cannot be tested", "NOT VERIFIABLE", "This split must not be described as batch-disjoint")
    g = m.groupby("Similarity_Group_ID").Partition.nunique()
    add("Similarity groups found in more than one partition", int((g > 1).sum()), "FAIL" if (g > 1).any() else "PASS",
        f"{(m.Similarity_Group_ID.value_counts() > 1).sum()} groups with 2 or more images; these are not batches")
    d = int(m.Image_ID.duplicated().sum()); add("Images listed more than once", d, "FAIL" if d else "PASS")
    miss = int((m.groupby("Class_Key").Partition.nunique() < 3).sum())
    add("Product and class combinations missing from a partition", miss, "FAIL" if miss else "PASS", f"{m.Class_Key.nunique()} combinations checked")
    for p, t in zip(PARTS, SHARE):
        s = float((m.Partition == p).mean()); ok = abs(s - t) < 0.01
        add(f"{p} share", f"{100 * s:.2f}%", "PASS" if ok else "WARNING",
            f"target {t:.0%}" + ("; small classes are rounded and groups are never divided" if ok else "; whole groups cannot always be divided exactly"))
    return pd.DataFrame(rows)


def run(manifest):
    f = REVIEW / "similarity_groups_by_image.csv"
    if not f.is_file():
        raise RuntimeError("Similarity groups not found. Run: python week02/similarity_analysis.py")
    m = manifest.merge(pd.read_csv(f)[["Image_ID", "Similarity_Group_ID", "Similarity_Group_Size"]], on="Image_ID", how="left", validate="1:1")
    if m.Similarity_Group_ID.isna().any():
        raise RuntimeError("Some images have no similarity group. Run similarity_analysis.py again.")
    if (m.Batch_ID != batch_splitting.NOT_PROVIDED).any():
        log.info("Real batch IDs found: using batch-disjoint splitting")
        m = batch_splitting.batch_disjoint_split(m)
        batch_splitting.batch_leakage_report(m).to_csv(REVIEW / "batch_leakage_verification_report.csv", index=False)
    else:
        log.info("No manufacturing batch IDs: using similarity-group splitting (not batch-disjoint)")
        m = group_split(m)
    v = verify(m)
    cols = ["Image_ID", "Image_Path", "Mask_Path", "Product_Category", "Defect_Class", "Class_Key", "Batch_ID",
            "Similarity_Group_ID", "Similarity_Group_Size", "Split", "Partition"]
    t = m[cols].rename(columns={"Split": "Original_MVTec_Split"})
    SPLITS.mkdir(parents=True, exist_ok=True)
    t.to_csv(SPLITS / "all_partitions.csv", index=False)
    for p in PARTS:
        (SPLITS / p).mkdir(exist_ok=True)
        t[t.Partition == p].to_csv(SPLITS / p / f"{p}.csv", index=False)
    pd.crosstab(t.Class_Key, t.Partition)[list(PARTS)].to_csv(OUT / "split_by_class.csv")
    v.to_csv(OUT / "batch_split_verification.csv", index=False)
    log.info("Split check:\n%s", v.to_string(index=False))
    if (v.Status == "FAIL").any():
        raise RuntimeError("The split failed a check. See week02_output/batch_split_verification.csv")
    return t, v


if __name__ == "__main__":
    run(load_manifest())
