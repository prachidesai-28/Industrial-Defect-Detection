"""REVIEW FIX - Find images that show the same item or surface, and put them in similarity groups.

A similarity group is NOT a manufacturing batch. It only says "these pictures look alike".

Two measurements are used, because pHash alone is not enough:
  1. pHash (perceptual hash): a 256-bit fingerprint of the overall picture. The distance is the
     number of different bits: 0 = same look, about 128 = unrelated.
  2. Detail score: the two pictures are lined up (shift and small rotation), then the fine detail
     is compared where they overlap. 1 = same detail. This finds shifted photos, which pHash
     misses, and rejects different items photographed in the same position, which pHash accepts.
Pills need a third one: all pills share the same shape and imprint, and only the coloured speckles
tell them apart. The speckle score removes the average pill and compares what is left.

Run alone:  python week02/similarity_analysis.py     (needs the resized images)
"""
import hashlib

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.fft as fft

from common import OUT, RESIZED, REVIEW, WORKERS, load_manifest, log, parallel, read_image

HASH_BITS = 256
PHASH_NEAR_IDENTICAL = 12        # up to 12 of 256 bits: grouped directly
PHASH_CANDIDATE = 60             # up to 60 bits: worth a detail comparison
TOP_SHIFTED, TOP_PHASH = 500, 300     # pairs per product that get the detailed comparison
# Lowest detail score that puts two images in one group. The values were chosen by viewing pairs
# above and below each cut-off (see similarity_threshold_validation.png).
DETAIL_THRESHOLD = {
    "cable": 0.70, "carpet": 0.70, "hazelnut": 0.70, "tile": 0.70, "wood": 0.70,       # every item has its own pattern
    "leather": 0.85, "screw": 0.85,                                                     # pattern or shape partly repeats
    "bottle": 0.92, "capsule": 0.92, "grid": 0.92, "metal_nut": 0.92, "pill": 0.92,    # different items look almost equal
    "toothbrush": 0.92, "transistor": 0.92, "zipper": 0.92}
DEFAULT_THRESHOLD = 0.85
SPECKLE_THRESHOLD = {"pill": 0.45}
SMALL, MID = 128, 256


def phash(gray):
    """256-bit perceptual hash: shrink, keep the 16 x 16 coarsest DCT patterns, compare with the median."""
    d = cv2.dct(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32))[:16, :16].ravel()
    return d > np.median(d[1:])


def phash_hex(bits):
    return np.packbits(bits).tobytes().hex()


def fine_detail(x, small, large, area):
    """Keep edges and texture only, with even strength, so that lighting does not matter."""
    x = x.astype(np.float32)
    h = cv2.GaussianBlur(x, (0, 0), small) - cv2.GaussianBlur(x, (0, 0), large)
    return h / (np.sqrt(cv2.GaussianBlur(h * h, (0, 0), area)) + 2)


def prepare(path):
    img = read_image(path); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = fine_detail(cv2.resize(gray, (SMALL, SMALL), interpolation=cv2.INTER_AREA), 0.6, 2.5, 8)
    w = np.hanning(SMALL + 2)[1:-1] ** 0.25
    s = s * np.outer(w, w); s -= s.mean(); s /= np.linalg.norm(s) + 1e-9
    return dict(hash=phash(gray), pixels=hashlib.sha256(img.tobytes()).hexdigest(), small=s.astype(np.float32),
                mid=cv2.resize(gray, (MID, MID), interpolation=cv2.INTER_AREA))


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def detail_score(a, b, dy, dx):
    """Line up b with a, starting from the shift found before. Returns (score, share that overlaps)."""
    start, flags = np.float32([[1, 0, -dx], [0, 1, -dy]]), cv2.WARP_INVERSE_MAP
    ones = np.ones((MID, MID), np.uint8)
    options = [start]
    try:
        f = lambda z: cv2.GaussianBlur(z, (0, 0), 1.0).astype(np.float32)
        seen = cv2.warpAffine(ones * 255, start, (MID, MID), flags=cv2.INTER_NEAREST | flags)
        options.append(cv2.findTransformECC(f(a), f(b), start.copy(), cv2.MOTION_EUCLIDEAN, (3, 30, 1e-4), seen, 3)[1])
    except cv2.error:                                            # no better position found: keep the start
        pass
    da, db, best = fine_detail(a, 1, 4, 12), fine_detail(b, 1, 4, 12), (0.0, 0.0)
    for M in options:
        both = cv2.erode(cv2.warpAffine(ones, M, (MID, MID), flags=cv2.INTER_NEAREST | flags), np.ones((9, 9), np.uint8), borderValue=0) > 0
        if both.mean() < 0.1:                                    # too little overlap to judge
            continue
        s = correlation(da[both], cv2.warpAffine(db, M, (MID, MID), flags=cv2.INTER_LINEAR | flags)[both])
        if s > best[0]:
            best = (s, float(both.mean()))
    return best


def speckle_scores(paths, size=192, reach=14):
    """For every pair: how well the marks that are unique to each item match (small shifts allowed)."""
    def one(p):
        lab = cv2.cvtColor(cv2.resize(read_image(RESIZED / p), (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
        return np.stack([cv2.GaussianBlur(lab[..., k], (0, 0), 1) - cv2.GaussianBlur(lab[..., k], (0, 0), 6) for k in range(3)])
    X = np.stack(parallel(one, paths)); middle = np.median(X, 0)
    spread = np.stack([cv2.GaussianBlur(z, (0, 0), 2) for z in np.sqrt(((X - middle) ** 2).mean(0))])
    Z = np.clip((X - middle) / (spread + 1), -4, 4)
    Z -= Z.mean((2, 3), keepdims=True); Z /= np.sqrt((Z ** 2).sum((1, 2, 3), keepdims=True)) + 1e-6
    Q, out = fft.rfft2(Z.astype(np.float32), axes=(2, 3), workers=WORKERS), []
    for i in range(len(X) - 1):
        c = fft.irfft2((Q[i][None] * np.conj(Q[i + 1:])).sum(1), s=(size, size), axes=(1, 2), workers=WORKERS)
        c = np.concatenate([c[:, :reach], c[:, -reach:]], 1); c = np.concatenate([c[:, :, :reach], c[:, :, -reach:]], 2)
        out.append(c.reshape(len(c), -1).max(1))
    return np.concatenate(out)


def compare_product(g):
    """Compare every pair of images of one product."""
    data = parallel(lambda p: prepare(RESIZED / p), g.Image_Path)
    H = np.stack([d["hash"] for d in data]).astype(np.int16)
    Q = fft.rfft2(np.stack([d["small"] for d in data]), axes=(1, 2), workers=WORKERS)
    out = []
    for i in range(len(g) - 1):                                  # best shift against all later images at once
        c = fft.irfft2(Q[i][None] * np.conj(Q[i + 1:]), s=(SMALL, SMALL), axes=(1, 2), workers=WORKERS).reshape(-1, SMALL ** 2)
        k = c.argmax(1); y, x = np.divmod(k, SMALL)
        back = lambda v: np.where(v > SMALL // 2, v - SMALL, v) * (MID // SMALL)
        out.append(pd.DataFrame(dict(i=i, j=np.arange(i + 1, len(g)), pHash_Distance=np.abs(H[i] - H[i + 1:]).sum(1),
                                     coarse=c[np.arange(len(k)), k], dy=back(y), dx=back(x))))
    d = pd.concat(out, ignore_index=True)
    pick = (d.coarse.rank(ascending=False, method="first") <= TOP_SHIFTED) | (d.pHash_Distance <= PHASH_NEAR_IDENTICAL) | \
           ((d.pHash_Distance <= PHASH_CANDIDATE) & (d.pHash_Distance.rank(method="first") <= TOP_PHASH))
    product = g.Product_Category.iloc[0]
    d["Speckle_Score"] = np.nan
    if product in SPECKLE_THRESHOLD:
        d["Speckle_Score"] = speckle_scores(g.Image_Path)
        pick |= d.Speckle_Score >= SPECKLE_THRESHOLD[product]
    c = d[pick].copy()
    c["Detail_Score"], c["Overlap"] = zip(*parallel(lambda r: detail_score(data[r.i]["mid"], data[r.j]["mid"], r.dy, r.dx), c.itertuples()))
    ids, cls = g.Image_ID.to_numpy(), g.Defect_Class.to_numpy()
    c.insert(0, "Product_Category", product)
    c.insert(1, "Image_ID_A", ids[c.i]); c.insert(2, "Image_ID_B", ids[c.j]); c["Class_A"], c["Class_B"] = cls[c.i], cls[c.j]
    px = np.array([x["pixels"] for x in data]); c["Exact_Duplicate"] = px[c.i] == px[c.j]
    info = pd.DataFrame(dict(Image_ID=ids, pHash=[phash_hex(x["hash"]) for x in data], Pixel_Hash=px))
    return c.drop(columns=["i", "j", "coarse"]), info, len(d)


def link(pairs):
    """Decide which pairs belong together, and record the rule that decided it."""
    t = pairs.Product_Category.map(DETAIL_THRESHOLD).fillna(DEFAULT_THRESHOLD)
    rules = [pairs.Exact_Duplicate, pairs.pHash_Distance <= PHASH_NEAR_IDENTICAL,
             (pairs.Detail_Score >= t) & (pairs.pHash_Distance <= PHASH_CANDIDATE), pairs.Detail_Score >= t,
             pairs.Speckle_Score >= pairs.Product_Category.map(SPECKLE_THRESHOLD)]
    pairs["Detail_Threshold"] = t
    pairs["Link_Rule"] = np.select(rules, ["Exact duplicate", "pHash near-identical", "pHash and detail", "Detail (shifted photo)", "Speckle pattern"], "")
    pairs["Linked"] = np.where(pairs.Link_Rule != "", "Yes", "No")
    pairs["pHash_Similarity"] = 1 - pairs.pHash_Distance / HASH_BITS
    return pairs


def make_groups(ids, linked):
    """If A is linked to B and B to C, then A, B and C form one group. Every image gets a group."""
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in zip(linked.Image_ID_A, linked.Image_ID_B):
        parent[find(a)] = find(b)
    first, out = {}, []
    for i in ids:
        out.append(first.setdefault(find(i), f"SIM_{len(first) + 1:04d}"))
    g = pd.DataFrame(dict(Image_ID=list(ids), Similarity_Group_ID=out))
    g["Similarity_Group_Size"] = g.groupby("Similarity_Group_ID").Image_ID.transform("size")
    return g


def threshold_tables(pairs):
    """What would pHash alone have done? And how clear is the gap at each product's threshold?"""
    ok = (pairs.Detail_Score >= pairs.Detail_Threshold) | (pairs.Link_Rule == "Speckle pattern")
    bands = pd.cut(pairs.pHash_Distance, [-1, 12, 20, 30, 40, 60, HASH_BITS], labels=["0-12", "13-20", "21-30", "31-40", "41-60", "over 60"])
    a = pd.DataFrame(dict(Pairs_Compared=pairs.groupby(bands, observed=False).size(), Detail_Confirmed=ok.groupby(bands, observed=False).sum()))
    a["Confirmed_Percent"] = (100 * a.Detail_Confirmed / a.Pairs_Compared.clip(lower=1)).round(1)
    a.reset_index(names="pHash_Distance").to_csv(REVIEW / "similarity_phash_bands.csv", index=False)
    rows = []
    for p, g in pairs.groupby("Product_Category"):
        t = g.Detail_Threshold.iloc[0]; up, lo = g[g.Detail_Score >= t].Detail_Score, g[g.Detail_Score < t].Detail_Score
        rows.append(dict(Product_Category=p, Detail_Threshold=t, Pairs_Linked=int((g.Linked == "Yes").sum()),
                         Lowest_Score_Above=up.min() if len(up) else "", Highest_Score_Below=lo.max()))
    pd.DataFrame(rows).round(3).to_csv(REVIEW / "similarity_thresholds.csv", index=False)


def aligned_crops(m, r, size=300):
    a, b = read_image(RESIZED / m[r.Image_ID_A]), read_image(RESIZED / m[r.Image_ID_B])
    s = a.shape[0]; dy, dx = int(r.dy * s / MID), int(r.dx * s / MID)
    y0, y1, x0, x1 = max(0, dy), min(s, s + dy), max(0, dx), min(s, s + dx)
    p, q = a[y0:y1, x0:x1], b[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    n = min(*p.shape[:2], int(size * s / 512)); cy, cx = (p.shape[0] - n) // 2, (p.shape[1] - n) // 2
    return [cv2.cvtColor(z[cy:cy + n, cx:cx + n], cv2.COLOR_BGR2RGB) for z in (p, q)]


def figures(manifest, pairs):
    """Pairs just above and just below the threshold, so anyone can judge the choice."""
    paths = manifest.set_index("Image_ID").Image_Path
    names = ["carpet", "hazelnut", "leather", "pill", "tile", "wood", "zipper", "transistor"]
    fig, ax = plt.subplots(len(names), 4, figsize=(8.6, 2.35 * len(names)))
    for row, p in zip(ax, names):
        g = pairs[(pairs.Product_Category == p) & (pairs.pHash_Distance > PHASH_NEAR_IDENTICAL) & (pairs.Link_Rule != "Speckle pattern")]
        up, lo = g[g.Linked == "Yes"].nsmallest(1, "Detail_Score"), g[g.Linked == "No"].nlargest(1, "Detail_Score")
        for k, (sel, word) in enumerate([(up, "GROUPED"), (lo, "NOT GROUPED")]):
            for a in row[2 * k:2 * k + 2]: a.set_xticks([]); a.set_yticks([])
            if not len(sel): continue
            r = sel.iloc[0]
            for a, im, i in zip(row[2 * k:], aligned_crops(paths, r), (r.Image_ID_A, r.Image_ID_B)):
                a.imshow(im); a.set_xlabel(i.split("_", 1)[1], fontsize=6)
            row[2 * k].set_title(f"{word}: detail {r.Detail_Score:.2f}, pHash {r.pHash_Distance}", fontsize=7.5, loc="left",
                                 color="#1F6B3A" if k == 0 else "#A03020")
    fig.suptitle("Closest pairs on each side of the threshold (lined up)", fontsize=11); fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(REVIEW / "similarity_threshold_validation.png", dpi=110, facecolor="white"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.6)); order = sorted(pairs.Product_Category.unique()); rng = np.random.default_rng(0)
    for y, p in enumerate(order):
        g = pairs[pairs.Product_Category == p]; j = y + rng.uniform(-0.28, 0.28, len(g)); yes = (g.Linked == "Yes").to_numpy()
        ax.scatter(g.Detail_Score[~yes], j[~yes], s=3, color="#A9B4BE", label="Not grouped" if y == 0 else None)
        ax.scatter(g.Detail_Score[yes], j[yes], s=7, color="#C4512D", label="Grouped" if y == 0 else None)
        ax.plot([g.Detail_Threshold.iloc[0]] * 2, [y - 0.42, y + 0.42], color="#1F3A5F", lw=2, label="Threshold" if y == 0 else None)
    ax.set_yticks(range(len(order)), order); ax.invert_yaxis(); ax.set_xlim(0, 1.01); ax.set_xlabel("Detail score after lining up (1 = same detail)")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), markerscale=2)
    fig.tight_layout(); fig.savefig(REVIEW / "similarity_scores.png", dpi=130, facecolor="white"); plt.close(fig)


def run(manifest):
    pairs, info, total = [], [], 0
    for p, g in manifest.groupby("Product_Category"):
        c, i, n = compare_product(g); pairs.append(c); info.append(i); total += n
        log.info("  %-11s %6d pairs compared, %d examined in detail", p, n, len(c))
    pairs, info = link(pd.concat(pairs, ignore_index=True)), pd.concat(info, ignore_index=True)
    linked = pairs[pairs.Linked == "Yes"]
    # Identical pictures are linked even across products (none are expected).
    same = info[info.Pixel_Hash.duplicated(keep=False)].groupby("Pixel_Hash").Image_ID.agg(list)
    extra = pd.DataFrame([(v[0], x) for v in same for x in v[1:]], columns=["Image_ID_A", "Image_ID_B"])
    groups = make_groups(manifest.Image_ID, pd.concat([linked[["Image_ID_A", "Image_ID_B"]], extra])).merge(info, on="Image_ID")
    groups["Exact_Duplicate"] = groups.Pixel_Hash.duplicated(keep=False)
    keep = ["Product_Category", "Image_ID_A", "Image_ID_B", "Class_A", "Class_B", "pHash_Distance", "pHash_Similarity", "Detail_Score", "Overlap",
            "Detail_Threshold", "Speckle_Score", "Exact_Duplicate", "Linked", "Link_Rule"]
    pairs.sort_values(["Linked", "Product_Category", "Detail_Score"], ascending=[False, True, False])[keep].round(4).to_csv(
        REVIEW / "similarity_analysis.csv", index=False)
    groups.to_csv(REVIEW / "similarity_groups_by_image.csv", index=False)
    threshold_tables(pairs); figures(manifest, pairs)
    many = groups[groups.Similarity_Group_Size > 1]
    log.info("%d pairs compared by pHash, %d in detail, %d linked", total, len(pairs), len(linked))
    log.info("%d groups with 2 or more images, holding %d images; largest group %d", many.Similarity_Group_ID.nunique(), len(many), groups.Similarity_Group_Size.max())
    pd.DataFrame([dict(Pairs_Compared=total, Pairs_In_Detail=len(pairs), Pairs_Linked=len(linked))]).to_csv(REVIEW / "similarity_counts.csv", index=False)
    return pairs, groups


if __name__ == "__main__":
    run(load_manifest())
