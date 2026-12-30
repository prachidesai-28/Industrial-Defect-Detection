"""REVIEW FIX - Batch ID investigation, and the updated Week 01 files and review tables.
Run alone:  python week02/update_deliverables.py     (after the split and leakage check)
"""
import re
import shutil

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from PIL import Image

from batch_splitting import NOT_PROVIDED
from common import RAW, REVIEW, SPLITS, WEEK01, load_manifest, log, parallel, read_image, read_mask

NEW = ["Manufacturing_Batch_ID", "Batch_ID_Availability", "Similarity_Group_ID", "Dataset_Partition", "Duplicate_Status", "Similarity_Status"]
WORDS = re.compile(r"(?<![a-z])(batch|lot|serial|production[ _-]?(run|date)|shift[ _-]?id|line[ _-]?id)(?![a-z])", re.I)
GUIDE = [("Batch_ID / Manufacturing_Batch_ID", "The real factory batch. 'Not Provided' because MVTec AD does not publish it. Never filled in by guessing."),
         ("Batch_ID_Availability", "'Not Provided' or 'Provided'."),
         ("Similarity_Group_ID", "Images that look alike share an ID (SIM_...). Calculated from the pictures. NOT a manufacturing batch."),
         ("Dataset_Partition", "train, validation or test. A choice made for this project, not a property of the product."),
         ("Duplicate_Status", "Whether another image has exactly the same pixels."),
         ("Similarity_Status", "'Unique' or 'Similar group (n images)'.")]


def batch_investigation(m):
    """Look for batch information everywhere it could be, and record what was found."""
    rows = []

    def add(where, found, checked, finding):
        rows.append(dict(Source_Checked=where, Items_Checked=checked, Batch_References_Found=found, Finding=finding))

    def meta(p):
        with Image.open(RAW / p) as im:
            info = {k: v for k, v in im.info.items()}; exif = dict(im.getexif())
        return " ".join(f"{k}={v}" for k, v in {**info, **exif}.items() if isinstance(v, (str, int, float, tuple))), sorted(info), len(exif)
    names = [p for p in m.Source_Image_Path if WORDS.search(p)]
    add("Folder and file names", len(names), len(m), "Names give the product, split, defect type and a number")
    info = parallel(meta, m.Image_Path)
    add("Metadata stored inside the image files", sum(bool(WORDS.search(t)) for t, _, _ in info), len(info),
        "Fields present: " + (", ".join(sorted({k for _, ks, _ in info for k in ks})) or "none") + f"; files with EXIF data: {sum(n > 0 for _, _, n in info)}")
    docs = sorted(RAW.rglob("*.txt"))
    add("Readme and license files", sum(bool(WORDS.search(d.read_text(errors="ignore"))) for d in docs), len(docs), "Describe the folders and the license only")
    dpi = pd.Series(["dpi" in ks for _, ks, _ in info]).groupby(m.Product_Category.to_numpy()).nunique()
    add("Resolution tag (dpi) as a hidden group", 0, len(info), "Same for every image of a product, so it cannot separate batches" if (dpi == 1).all() else "Varies inside a product, but has no documented meaning")
    add("Image numbers (000, 001, ...)", 0, len(m), "An order only. No source says that it follows production")
    add("MVTec train and test folders", 0, m.Split.nunique(), "Made for the benchmark, not for production")
    real = int((m.Batch_ID != NOT_PROVIDED).sum())
    add("Batch_ID column of the Week 01 manifest", real, len(m), f"{real} images have a real batch ID")
    r = pd.DataFrame(rows)
    r["Conclusion"] = "Batch IDs provided" if real else "Manufacturing batch IDs: Not Provided"
    r.to_csv(WEEK01 / "batch_verification_report.csv", index=False)
    log.info("Batch ID investigation:\n%s", r.iloc[:, :4].to_string(index=False))
    return r


def consistency_report(m, linked):
    """Check the labels and original masks again from the files."""
    bad = m[m.Defect_Class != "normal"]

    def mask_problem(r):
        if not r.Mask_Path: return "missing"
        k = read_mask(RAW / r.Mask_Path)
        return "size" if k.shape != (r.Height, r.Width) else ("" if k.any() else "empty")
    p = pd.Series(parallel(mask_problem, bad.itertuples()))
    word = bad.groupby("Defect_Class").Product_Category.nunique()
    mixed = linked[(linked.Class_A == "normal") != (linked.Class_B == "normal")]
    diff = linked[(linked.Class_A != linked.Class_B) & (linked.Class_A != "normal") & (linked.Class_B != "normal")]
    rows = [("Product category matches the folder", int((m.Product_Category != m.Source_Image_Path.str.split("/").str[0]).sum()), "", 1),
            ("Defect class matches the original folder label", int((m.Defect_Class != m.Original_Label.replace("good", "normal")).sum()), "'good' is renamed 'normal'", 1),
            ("Defective images without a mask", int((p == "missing").sum()), f"{len(bad):,} defective images", 1),
            ("Masks with a different size from the image", int((p == "size").sum()), "", 1), ("Empty masks", int((p == "empty").sum()), "", 1),
            ("Normal images that have a mask", int(((m.Defect_Class == "normal") & (m.Mask_Path != "")).sum()), "", 1),
            ("Duplicate Image_ID values", int(m.Image_ID.duplicated().sum()), "", 1),
            ("Exact duplicate images", int(m.Exact_Duplicate.sum()), "Decoded pixels compared", 1),
            ("Defect names used by more than one product", int((word > 1).sum()), "Use product and class together as the label", 0),
            ("Look-alike pairs with one normal and one defective image", len(mixed), "Expected: the same item or surface with and without a defect, or items in the same pose. Must stay in one partition", 0),
            ("Look-alike pairs with two different defect classes", len(diff), "Kept in one partition", 0)]
    r = pd.DataFrame([dict(Check=c, Count=n, Status=("PASS" if n == 0 else "FAIL") if test else "INFO", Note=t) for c, n, t, test in rows])
    r.to_csv(WEEK01 / "annotation_consistency_report.csv", index=False)
    return r


def style(ws, widths=None):
    for c in ws[1]:
        c.font, c.fill, c.alignment = Font(name="Arial", size=10, bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F3A5F"), Alignment(wrap_text=True, vertical="center")
    for row in ws.iter_rows(min_row=2):
        for c in row: c.font = Font(name="Arial", size=10)
    for k, w in (widths or {}).items(): ws.column_dimensions[k].width = w
    ws.freeze_panes = "A2"


def update_manifest(m):
    """Add the six new columns to the Week 01 CSV and Excel manifests. Safe to run again."""
    base = pd.read_csv(WEEK01 / "image_manifest.csv", keep_default_na=False).drop(columns=NEW, errors="ignore")
    out = base.merge(m[["Image_ID"] + NEW], on="Image_ID", how="left", validate="1:1")
    if out[NEW].isna().any().any() or len(out) != len(m):
        raise RuntimeError("The manifest and the split do not list the same images")
    for f in (WEEK01 / "image_manifest.csv", REVIEW / "updated_image_manifest.csv"):
        out.to_csv(f, index=False)
    wb = openpyxl.load_workbook(WEEK01 / "image_manifest.xlsx")
    ws, k = wb["Image_Manifest"], len(base.columns)
    if [c.value for c in ws[1]][:k] != list(base.columns) or ws.max_row != len(out) + 1:
        raise RuntimeError("image_manifest.xlsx does not match image_manifest.csv. Run week01_pipeline.py again.")
    for r, row in enumerate([NEW] + out[NEW].values.tolist(), 1):
        for c, v in enumerate(row, k + 1): ws.cell(r, c, v)
    style(ws, {"K": 26, "L": 22, "M": 22, "N": 18, "O": 22, "P": 28}); ws.auto_filter.ref = ws.dimensions
    for name in ("Column_Guide", "Similarity_Groups"):
        if name in wb.sheetnames: del wb[name]
    g = wb.create_sheet("Column_Guide", 1); g.append(["Column", "Meaning"])
    for x in GUIDE: g.append(x)
    style(g, {"A": 38, "B": 110})
    s = wb.create_sheet("Similarity_Groups")
    many = m[m.Similarity_Group_Size > 1].sort_values(["Product_Category", "Similarity_Group_ID", "Image_ID"])
    s.append(["Similarity_Group_ID", "Product_Category", "Image_ID", "Defect_Class", "Dataset_Partition"])
    for x in many[["Similarity_Group_ID", "Product_Category", "Image_ID", "Defect_Class", "Dataset_Partition"]].values.tolist(): s.append(x)
    style(s, {"A": 22, "B": 20, "C": 46, "D": 24, "E": 20})
    q, n = wb["Summary"], len(out) + 1
    if q.max_row > 15: q.delete_rows(16, q.max_row - 15)
    col = lambda c: f"Image_Manifest!${c}$2:${c}${n}"
    extra = [("Images in similarity groups of 2 or more", f'=COUNTIF({col("P")},"Similar group*")', "Similarity_Status; these are not batches")]
    extra += [(f"Images in {p}", f'=COUNTIF({col("N")},"{p}")', "Dataset_Partition") for p in ("train", "validation", "test")]
    for i, x in enumerate(extra, 16):
        for c, v in enumerate(x, 1): q.cell(i, c, v).font = Font(name="Arial", size=10)
        q.cell(i, 2).number_format = "#,##0"
    wb.save(WEEK01 / "image_manifest.xlsx"); shutil.copy2(WEEK01 / "image_manifest.xlsx", REVIEW / "updated_image_manifest.xlsx")
    return out


def group_and_split_reports(m, linked):
    many, L = m[m.Similarity_Group_Size > 1], linked.assign(G=linked.Image_ID_A.map(m.set_index("Image_ID").Similarity_Group_ID)).groupby("G")
    g = many.groupby("Similarity_Group_ID")
    r = pd.DataFrame(dict(Product_Category=g.Product_Category.first(), Images=g.size(), Dataset_Partition=g.Dataset_Partition.agg(lambda s: " + ".join(sorted(set(s)))),
                          Defect_Classes=g.Defect_Class.agg(lambda s: ", ".join(sorted(set(s)))), Lowest_Linked_Detail_Score=L.Detail_Score.min(),
                          Smallest_pHash_Distance=L.pHash_Distance.min(), Link_Rules=L.Link_Rule.agg(lambda s: ", ".join(sorted(set(s)))),
                          Manufacturing_Batch_ID=g.Manufacturing_Batch_ID.first(), Image_IDs=g.Image_ID.agg("; ".join))).reset_index()
    r.to_csv(REVIEW / "similarity_group_report.csv", index=False)

    def dist(level, key, d):
        c = pd.crosstab(key, d.Dataset_Partition).reindex(columns=["train", "validation", "test"], fill_value=0)
        t = pd.DataFrame(dict(Level=level, Name=c.index, Images=c.sum(axis=1).to_numpy()))
        for p in c.columns:
            t[p.capitalize()] = c[p].to_numpy(); t[p.capitalize() + "_Percent"] = (100 * c[p] / c.sum(axis=1)).round(1).to_numpy()
        t["Similar_Groups"] = [d[(key == k) & (d.Similarity_Group_Size > 1)].Similarity_Group_ID.nunique() for k in c.index]
        t["Largest_Group"] = [int(d[key == k].Similarity_Group_Size.max()) for k in c.index]
        return t
    cond = pd.Series(np.where(m.Defect_Class == "normal", "Normal", "Defective"), m.index)
    s = pd.concat([dist("All images", pd.Series("All", m.index), m), dist("Condition", cond, m), dist("Product", m.Product_Category, m), dist("Product and class", m.Class_Key, m)])
    s["Target_Percent"] = "70 / 15 / 15"
    s.to_csv(REVIEW / "similarity_split_report.csv", index=False)
    return r, s


def summary(m, inv, cons, leak, counts):
    many = m[m.Similarity_Group_Size > 1]; n = m.Dataset_Partition.value_counts(); real = (m.Manufacturing_Batch_ID != NOT_PROVIDED).any()
    old = leak[leak.Area == "Comparison"]
    lines = ["INDUSTRIAL DEFECT DETECTION - UPDATED DATASET SUMMARY", "=" * 54, "",
             "Dataset            MVTec AD, Kaggle ipythonx/mvtec-ad version 2, CC BY-NC-SA 4.0",
             f"Images             {len(m):,} ({(m.Defect_Class == 'normal').sum():,} normal, {(m.Defect_Class != 'normal').sum():,} defective)",
             f"Products           {m.Product_Category.nunique()}", f"Defect classes     {m[m.Defect_Class != 'normal'].Class_Key.nunique()} (product + defect type)",
             f"Masks              {(m.Mask_Path != '').sum():,}", "", "1. MANUFACTURING BATCH IDs (a fact about production)",
             "   " + ("Provided" if real else "Not Provided. The dataset contains no batch metadata."),
             *([] if real else ["   A batch-disjoint split cannot be made or verified with this dataset."]), "",
             "2. SIMILARITY GROUPS (calculated from the pictures; NOT batches)", f"   Pairs compared by pHash           {counts.Pairs_Compared[0]:,}",
             f"   Pairs linked as look-alike        {counts.Pairs_Linked[0]:,}", f"   Groups with 2 or more images      {many.Similarity_Group_ID.nunique():,}",
             f"   Images in those groups            {len(many):,}", f"   Largest group                     {m.Similarity_Group_Size.max()}",
             f"   Exact duplicate images            {int(m.Exact_Duplicate.sum())}", "", "3. PARTITIONS (chosen for this project)"]
    lines += [f"   {p:<11}{n[p]:>6,}  {100 * n[p] / len(m):.2f}%" for p in ("train", "validation", "test")]
    lines += ["", "4. CHECKS", f"   Leakage checks    {(leak.Status == 'PASS').sum()} passed, {(leak.Status == 'FAIL').sum()} failed, {(leak.Status == 'NOT VERIFIABLE').sum()} not verifiable (batches)",
              f"   Annotation checks {(cons.Status == 'PASS').sum()} passed, {(cons.Status == 'FAIL').sum()} failed"]
    if len(old):
        lines += [f"   Look-alike pairs separated across partitions: {old.Problems_Found.iloc[0]} before the review, {leak[leak.Check.str.startswith('Linked look-alike')].Problems_Found.iloc[0]} now"]
    for f in (WEEK01 / "dataset_summary.txt", REVIEW / "updated_dataset_summary.txt"):
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(manifest):
    rd = lambda p: pd.read_csv(p, keep_default_na=False)
    g, t = rd(REVIEW / "similarity_groups_by_image.csv"), rd(SPLITS / "all_partitions.csv")
    m = manifest.merge(g[["Image_ID", "Similarity_Group_ID", "Similarity_Group_Size", "Exact_Duplicate"]], on="Image_ID").merge(
        t[["Image_ID", "Partition"]].rename(columns={"Partition": "Dataset_Partition"}), on="Image_ID")
    m["Manufacturing_Batch_ID"] = m.Batch_ID
    m["Batch_ID_Availability"] = np.where(m.Batch_ID == NOT_PROVIDED, "Not Provided", "Provided")
    m["Duplicate_Status"] = np.where(m.Exact_Duplicate, "Exact duplicate", "No exact duplicate")
    m["Similarity_Status"] = [f"Similar group ({n} images)" if n > 1 else "Unique" for n in m.Similarity_Group_Size]
    pairs = rd(REVIEW / "similarity_analysis.csv"); linked = pairs[pairs.Linked == "Yes"]
    inv, cons = batch_investigation(m), consistency_report(m, linked)
    update_manifest(m); group_and_split_reports(m, linked)
    summary(m, inv, cons, rd(REVIEW / "leakage_verification_report.csv"), pd.read_csv(REVIEW / "similarity_counts.csv"))
    log.info("Annotation checks:\n%s", cons.to_string(index=False)); log.info("Week 01 files and review tables updated")


if __name__ == "__main__":
    run(load_manifest())
