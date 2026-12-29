"""PHASE 6 - Train / validation / test partitions (70 / 15 / 15).

If the manifest has real Batch_ID values, every batch is kept in one partition.
MVTec AD has none, so no batch-disjoint claim is made. Instead, look-alike images found in
Week 01 are kept together. These "similarity groups" are NOT manufacturing batches.
Run alone:  python week02/dataset_splitting.py
"""
import numpy as np
import pandas as pd

from common import OUT, SEED, SPLITS, WEEK01, load_manifest, log

PARTS, SHARE = ("train", "validation", "test"), np.array([0.70, 0.15, 0.15])
NO_BATCH = "Not Provided"


def make_groups(m):
    """Images that must stay together: the same real batch, or a Week 01 near-duplicate pair."""
    parent = {i: i for i in m.Image_ID}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    f = WEEK01 / "near_duplicates.csv"
    pairs = pd.read_csv(f) if f.is_file() else pd.DataFrame(columns=["Image_ID_A", "Image_ID_B"])
    if not f.is_file():
        log.warning("near_duplicates.csv not found: look-alike images will not be grouped")
    for a, b in zip(pairs.Image_ID_A, pairs.Image_ID_B):
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    look = m.Image_ID.map(find)                       # look-alike groups, before batches are added
    size = look.map(look.value_counts())
    names = {r: f"SIM_{n:03d}" for n, r in enumerate(sorted(look[size > 1].unique()), 1)}
    for _, ids in m[m.Batch_ID != NO_BATCH].groupby(["Product_Category", "Batch_ID"]).Image_ID:
        ids = list(ids)
        for b in ids[1:]:
            parent[find(b)] = find(ids[0])
    root = m.Image_ID.map(find)
    return root, look.map(names).fillna("")


def target_counts(n):
    """Whole-number 70/15/15 targets, with at least one image in each part when n >= 3."""
    v = max(1, round(n * 0.15)) if n >= 3 else 0
    return np.array([n - 2 * v, v, v])


def split(m, seed=SEED):
    """Balance every product + defect class. Groups are placed first, then single images."""
    rng = np.random.default_rng(seed)
    m = m.copy()
    root, m["Similarity_Group"] = make_groups(m)
    want = {k: target_counts(n) for k, n in m.Class_Key.value_counts().items()}
    have = {k: np.zeros(3, int) for k in want}
    part, size = {}, root.value_counts()
    for r in size[size > 1].index:                                   # largest groups first
        counts = m.Class_Key[root == r].value_counts()
        score = sum(n * (want[k] - have[k]) / want[k].clip(1) for k, n in counts.items())
        p = int(np.argmax(score)); part[r] = p
        for k, n in counts.items():
            have[k][p] += n
    for k, g in m[~root.isin(part)].groupby("Class_Key"):
        ids = rng.permutation(g.Image_ID.to_numpy())
        need = (want[k] - have[k]).clip(0)
        need[0] += len(ids) - need.sum()                              # any difference goes to train
        while need[0] < 0:
            need[int(np.argmax(need))] -= 1; need[0] += 1
        for i, p in zip(ids, np.repeat([0, 1, 2], need)):
            part[i] = int(p)
    m["Partition"] = [PARTS[part[r]] for r in root]
    m["_group"] = root
    return m


def verify(m):
    """Test the finished split. Batch separation passes only if there is batch evidence."""
    real, rows = m[m.Batch_ID != NO_BATCH], []

    def add(check, result, status, note=""):
        rows.append(dict(Check=check, Result=result, Status=status, Note=note))
    n_b = real.groupby(["Product_Category", "Batch_ID"]).ngroups if len(real) else 0
    add("Real manufacturing batch IDs in the dataset", n_b, "INFO" if n_b else "NOT AVAILABLE",
        "" if n_b else "MVTec AD publishes no batch information")
    if n_b:
        leak = int((real.groupby(["Product_Category", "Batch_ID"]).Partition.nunique() > 1).sum())
        full = len(real) == len(m)
        add("Batches found in more than one partition", leak, "FAIL" if leak else ("PASS" if full else "PARTIAL"),
            "" if full else f"{len(m) - len(real)} images have no batch ID")
    else:
        add("Batches found in more than one partition", "Cannot be tested", "NOT VERIFIABLE",
            "This split must not be described as batch-disjoint")
    leak = int((m[m.Similarity_Group != ""].groupby("Similarity_Group").Partition.nunique() > 1).sum())
    add("Similarity groups found in more than one partition", leak, "FAIL" if leak else "PASS",
        f"{m[m.Similarity_Group != ''].Similarity_Group.nunique()} groups of look-alike images; these are not batches")
    d = int(m.Image_ID.duplicated().sum())
    add("Images listed more than once", d, "FAIL" if d else "PASS")
    x = int((m.groupby("SHA256").Partition.nunique() > 1).sum())
    add("Identical files in more than one partition", x, "FAIL" if x else "PASS")
    miss = int((m.groupby("Class_Key").Partition.nunique() < 3).sum())
    add("Product and class combinations missing from a partition", miss, "FAIL" if miss else "PASS", f"{m.Class_Key.nunique()} combinations checked")
    for p, t in zip(PARTS, SHARE):
        s = float((m.Partition == p).mean())
        add(f"{p} share", f"{100 * s:.2f}%", "PASS" if abs(s - t) < 0.01 else "WARNING",
            f"target {t:.0%}" + ("" if abs(s - t) < 0.01 else "; whole groups cannot always be divided exactly"))
    return pd.DataFrame(rows)


def run(manifest):
    m = split(manifest)
    v = verify(m)
    cols = ["Image_ID", "Image_Path", "Mask_Path", "Product_Category", "Defect_Class", "Class_Key", "Batch_ID",
            "Similarity_Group", "Split", "Partition"]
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
