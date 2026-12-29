#!/usr/bin/env python3
"""Week 01 - Kaggle industrial defect dataset: download, organise, manifest, audit, report.

Dataset : https://www.kaggle.com/datasets/ipythonx/mvtec-ad  (MVTec AD, CC BY-NC-SA 4.0)

  python week01_pipeline.py                         # download from Kaggle, then run everything
  python week01_pipeline.py --source path/to/mvtec  # use a copy that is already extracted
  python week01_pipeline.py --no-organize           # audit and manifests only, no second copy

Nothing is generated or guessed: a missing mask stays Missing and a missing batch ID stays
"Not Provided". Files in the source folder are only ever read.
"""
import argparse, collections, hashlib, json, os, re, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

KAGGLE_REF = "ipythonx/mvtec-ad"
KAGGLE_URL = "https://www.kaggle.com/datasets/" + KAGGLE_REF
NOT_PROVIDED = "Not Provided"
PUBLISHED_IMAGE_TOTAL = 5354          # Bergmann et al., IJCV 129:1038-1059 (2021)
NEAR_DUP_SIZE = 128                   # comparison size in pixels
NEAR_DUP_MAD = 1.5                    # mean absolute grey difference (0-255) to list a pair

REQUIRED = ["Image_ID", "Image_Name", "Product_Category", "Batch_ID", "Defect_Class",
            "Defect_Description", "Image_Path", "Mask_Availability", "Mask_Path",
            "Annotation_Status"]

# Descriptions were written after viewing one example (largest mask) of every class.
# They describe the class, not each individual image.
DESCRIPTIONS = {
 "bottle/broken_large": "Large breakage of the bottle rim", "bottle/broken_small": "Small chip or breakage of the bottle rim",
 "bottle/contamination": "Foreign matter inside or on the bottle", "cable/bent_wire": "Copper strands bent out of the conductor",
 "cable/cable_swap": "Inner cable of the wrong colour in a position", "cable/combined": "More than one cable defect in the same image",
 "cable/cut_inner_insulation": "Cut in the coloured inner insulation", "cable/cut_outer_insulation": "Cut in the outer insulation",
 "cable/missing_cable": "One or more inner cables missing", "cable/missing_wire": "Copper strands missing from a conductor",
 "cable/poke_insulation": "Puncture damage in the insulation", "capsule/crack": "Capsule shell cracked open",
 "capsule/faulty_imprint": "Printed text missing or misprinted", "capsule/poke": "Capsule shell punctured",
 "capsule/scratch": "Scratches on the capsule shell", "capsule/squeeze": "Capsule deformed by squeezing",
 "carpet/color": "Discoloured patch", "carpet/cut": "Cut through the weave", "carpet/hole": "Hole in the weave",
 "carpet/metal_contamination": "Metal fragment on the surface", "carpet/thread": "Loose thread on the surface",
 "grid/bent": "Mesh strands bent", "grid/broken": "Mesh strands broken", "grid/glue": "Glue residue on the mesh",
 "grid/metal_contamination": "Metal fragment on the mesh", "grid/thread": "Thread lying across the mesh",
 "hazelnut/crack": "Shell cracked open", "hazelnut/cut": "Cut in the shell", "hazelnut/hole": "Hole in the shell",
 "hazelnut/print": "White print marks on the shell", "leather/color": "Discoloured patch", "leather/cut": "Cut in the surface",
 "leather/fold": "Fold or crease", "leather/glue": "Glue residue on the surface", "leather/poke": "Small puncture",
 "metal_nut/bent": "Edge or tooth of the nut bent", "metal_nut/color": "Colour stain on the metal",
 "metal_nut/flip": "Nut lying upside down (orientation error)", "metal_nut/scratch": "Scratches on the metal",
 "pill/color": "Colour stain on the pill", "pill/combined": "More than one pill defect in the same image",
 "pill/contamination": "Foreign matter on the pill", "pill/crack": "Crack or chip in the pill",
 "pill/faulty_imprint": "Embossed imprint damaged or wrong", "pill/pill_type": "Pill of a different type (spots or speckles differ)",
 "pill/scratch": "Scratch on the pill surface", "screw/manipulated_front": "Screw tip damaged",
 "screw/scratch_head": "Scratch on the screw head", "screw/scratch_neck": "Scratch on the screw neck",
 "screw/thread_side": "Thread damage seen at the side", "screw/thread_top": "Thread damage at the top of the thread",
 "tile/crack": "Crack through the tile", "tile/glue_strip": "Transparent glue strip on the tile",
 "tile/gray_stroke": "Dark grey stroke on the tile", "tile/oil": "Oil stain on the tile", "tile/rough": "Abraded, roughened surface",
 "toothbrush/defective": "Bristle defect (dataset gives no finer type)", "transistor/bent_lead": "Lead bent",
 "transistor/cut_lead": "Lead cut short", "transistor/damaged_case": "Transistor case damaged",
 "transistor/misplaced": "Transistor out of position or absent", "wood/color": "Colour stain on the wood",
 "wood/combined": "More than one wood defect in the same image", "wood/hole": "Hole in the wood",
 "wood/liquid": "Liquid stain", "wood/scratch": "Scratches on the wood", "zipper/broken_teeth": "Zipper teeth broken",
 "zipper/combined": "More than one zipper defect in the same image", "zipper/fabric_border": "Damage at the fabric edge",
 "zipper/fabric_interior": "Damage inside the fabric area", "zipper/rough": "Zipper teeth roughened",
 "zipper/split_teeth": "Zipper teeth separated", "zipper/squeezed_teeth": "Zipper teeth squeezed out of shape",
}


def log(msg): print("[week01]", msg, flush=True)


def standardise(label):
    """One naming rule: lower snake_case, and the dataset's 'good' becomes 'normal'."""
    s = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return "normal" if s == "good" else s


def find_root(path):
    """Return the folder holding the category folders (each has train/ and test/)."""
    path = Path(path)
    for root in [path, *sorted(p for p in path.rglob("*") if p.is_dir())]:
        if any((c / "train").is_dir() and (c / "test").is_dir() for c in root.iterdir() if c.is_dir()):
            return root
    sys.exit(f"No MVTec AD category folders found under {path}")


def download():
    try:
        import kagglehub
    except ImportError:
        sys.exit("Run: pip install kagglehub   (or pass --source with an extracted copy)")
    log(f"Downloading {KAGGLE_REF} (about 5.3 GB)")
    return kagglehub.dataset_download(KAGGLE_REF + "/versions/2")   # pinned, so counts are reproducible


def read_image(p):
    data = p.read_bytes()
    out = {"sha": hashlib.sha256(data).hexdigest(), "ok": True, "text": ""}
    try:
        with Image.open(p) as im:
            im.load()
            out.update(size=im.size, mode=im.mode, fmt=im.format,
                       text=" ".join(f"{k}={v}" for k, v in getattr(im, "text", {}).items()),
                       pix=hashlib.sha256(repr((im.size, im.mode)).encode() + im.tobytes()).hexdigest())
            g = im.convert("L").resize((NEAR_DUP_SIZE,) * 2, Image.BILINEAR)
            out["thumb"] = np.asarray(g, dtype=np.float32).ravel()
    except Exception as e:                                       # unreadable file: record, don't stop
        out.update(ok=False, error=str(e), size=(0, 0), mode="", fmt="", pix="", thumb=None)
    return out


def read_mask(p):
    try:
        with Image.open(p) as im:
            a = np.asarray(im.convert("L"))
            return dict(ok=True, size=im.size, mode=im.mode, fmt=im.format,
                        values=sorted(int(v) for v in np.unique(a)), frac=float((a > 0).mean()))
    except Exception as e:
        return dict(ok=False, error=str(e), size=(0, 0), mode="", fmt="", values=[], frac=0.0)


def scan(root, workers):
    items = []
    for cat in sorted(d for d in root.iterdir() if d.is_dir() and (d / "test").is_dir()):
        for split in ("train", "test"):
            for cls in sorted(d for d in (cat / split).iterdir() if d.is_dir()):
                for img in sorted(cls.iterdir()):
                    if img.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
                        items.append((cat.name, split, cls.name, img))
    log(f"Reading {len(items)} images")
    with ThreadPoolExecutor(workers) as ex:
        info = list(ex.map(lambda t: read_image(t[3]), items))
    masks = {p.relative_to(root).as_posix(): p for p in sorted(root.glob("*/ground_truth/*/*")) if p.is_file()}
    log(f"Reading {len(masks)} masks")
    with ThreadPoolExecutor(workers) as ex:
        minfo = dict(zip(masks, ex.map(read_mask, masks.values())))
    return items, info, masks, minfo


def find_batch_evidence(root, items, info):
    """Look for batch data where it could be: folder/file names, PNG text, non-image files."""
    word = re.compile(r"(?<![a-z])(batch|lot|serial|production[ _-]?run)(?![a-z])", re.I)
    in_names = [i[3].relative_to(root).as_posix() for i in items if word.search(i[3].relative_to(root).as_posix())]
    in_png = [i[3].relative_to(root).as_posix() for i, d in zip(items, info) if word.search(d["text"])]
    other = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp")]
    in_docs = [p.relative_to(root).as_posix() for p in other
               if p.stat().st_size < 5e6 and word.search(p.read_text(errors="ignore"))]
    return dict(image_or_folder_names=in_names, png_text_fields=in_png, documents=in_docs,
                documents_checked=len(other), images_checked=len(items))


def find_duplicates(df, thumbs):
    exact = df[df.duplicated("Pixel_Hash", keep=False) & (df.Pixel_Hash != "")].sort_values("Pixel_Hash")
    rows, nearest = [], []
    for cat, g in df.groupby("Product_Category"):
        idx = [i for i in g.index if thumbs[i] is not None]
        T = np.stack([thumbs[i] for i in idx])
        for a in range(len(idx) - 1):
            d = np.abs(T[a + 1:] - T[a]).mean(1)
            nearest.append((float(d.min()), cat))
            for b in np.where(d < NEAR_DUP_MAD)[0]:
                x, y = df.loc[idx[a]], df.loc[idx[a + 1 + b]]
                rows.append(dict(Product_Category=cat, Image_ID_A=x.Image_ID, Image_ID_B=y.Image_ID,
                                 Class_A=x.Defect_Class, Class_B=y.Defect_Class, Split_A=x.Split, Split_B=y.Split,
                                 Mean_Abs_Difference=round(float(d[b]), 3),
                                 Exact_Pixel_Match=x.Pixel_Hash == y.Pixel_Hash))
    cols = ["Product_Category", "Image_ID_A", "Image_ID_B", "Class_A", "Class_B", "Split_A", "Split_B",
            "Mean_Abs_Difference", "Exact_Pixel_Match"]
    near = pd.DataFrame(rows, columns=cols).sort_values("Mean_Abs_Difference")
    return exact, near, pd.DataFrame(nearest, columns=["d", "cat"]).groupby("cat").d.min().round(3).to_dict()


def build(root, items, info, masks, minfo):
    rows, thumbs, used = [], [], set()
    for (cat, split, label, img), d in zip(items, info):
        cls, normal = standardise(label), standardise(label) == "normal"
        key = f"{cat}/{cls}"
        mrel = f"{cat}/ground_truth/{label}/{img.stem}_mask.png"
        m = None if normal else minfo.get(mrel)
        issues = []
        if not d["ok"]: issues.append("image unreadable")
        if split == "train" and not normal: issues.append("defective image in the normal-only train split")
        if not normal:
            if m is None: issues.append("mask missing")
            else:
                used.add(mrel)
                if not m["ok"]: issues.append("mask unreadable")
                else:
                    if m["size"] != d["size"]: issues.append("mask size differs from image")
                    if m["frac"] == 0: issues.append("mask is empty")
                    if not set(m["values"]) <= {0, 255}: issues.append("mask is not binary 0/255")
            if key not in DESCRIPTIONS: issues.append("class has no description")
        base = f"{cat}/batch_Not_Provided"
        rows.append({
            "Image_ID": f"MVTEC_{cat}_{split}_{cls}_{img.stem}", "Image_Name": img.name, "Product_Category": cat,
            "Batch_ID": NOT_PROVIDED, "Defect_Class": cls,
            "Defect_Description": "No defect" if normal else DESCRIPTIONS.get(key, "Not described"),
            "Image_Path": f"{base}/normal/{split}/{img.name}" if normal else f"{base}/defective/{cls}/{img.name}",
            "Mask_Availability": "Available" if m else "Missing",
            "Mask_Path": f"{base}/masks/{cls}/{img.stem}_mask.png" if m else "",
            "Annotation_Status": "Pending" if issues else "Verified",
            "Condition": "Normal" if normal else "Defective", "Split": split, "Original_Label": label,
            "Mask_Required": "No" if normal else "Yes", "Issues": "; ".join(issues),
            "Source_Image_Path": img.relative_to(root).as_posix(), "Source_Mask_Path": mrel if m else "",
            "Width": d["size"][0], "Height": d["size"][1], "Color_Mode": d["mode"], "Image_Format": d["fmt"],
            "Mask_Format": f"{m['fmt']} {m['mode']}" if m else "",
            "Defect_Area_Percent": round(100 * m["frac"], 4) if m else None,
            "SHA256": d["sha"], "Pixel_Hash": d["pix"]})
        thumbs.append(d["thumb"])
    df = pd.DataFrame(rows)
    if not df.Image_ID.is_unique: sys.exit("Image_ID values are not unique")
    return df, thumbs, sorted(set(masks) - used)


def organise(df, root, out):
    dst_root = out / "organized_dataset"
    pairs = [(r.Source_Image_Path, r.Image_Path) for r in df.itertuples()]
    pairs += [(r.Source_Mask_Path, r.Mask_Path) for r in df.itertuples() if r.Mask_Path]
    pairs += [(p.relative_to(root).as_posix(),) * 2 for p in root.rglob("*.txt")]      # readme + license
    log(f"Placing {len(pairs)} files in {dst_root}")
    for s, d in pairs:
        s, d = root / s, dst_root / d
        d.parent.mkdir(parents=True, exist_ok=True)
        if d.exists(): d.unlink()
        try: os.link(s, d)                       # no extra disk space on the same drive
        except OSError: shutil.copy2(s, d)
    bad = [d for s, d in pairs if (root / s).stat().st_size != (dst_root / d).stat().st_size]
    return len(pairs), bad


def tables(df):
    cat = df.groupby("Product_Category").agg(
        Images=("Image_ID", "size"), Normal=("Condition", lambda s: (s == "Normal").sum()),
        Defective=("Condition", lambda s: (s == "Defective").sum()),
        Masks_Available=("Mask_Availability", lambda s: (s == "Available").sum())).reset_index()
    cat.insert(4, "Defect_Classes", cat.Product_Category.map(
        df[df.Condition == "Defective"].groupby("Product_Category").Defect_Class.nunique()).fillna(0).astype(int))
    bad = df[df.Condition == "Defective"]
    cls = bad.groupby(["Product_Category", "Defect_Class", "Defect_Description"]).agg(
        Images=("Image_ID", "size"), Masks=("Mask_Availability", lambda s: (s == "Available").sum()),
        Median_Defect_Area_Percent=("Defect_Area_Percent", "median")).round(3).reset_index()
    shared = bad.groupby("Defect_Class").Product_Category.unique()
    shared = pd.DataFrame([(k, len(v), ", ".join(v)) for k, v in shared.items() if len(v) > 1],
                          columns=["Defect_Class", "Categories", "Used_In"]).sort_values("Categories", ascending=False)
    batch = df.groupby(["Product_Category", "Batch_ID"]).agg(
        Images=("Image_ID", "size"), Normal=("Condition", lambda s: (s == "Normal").sum()),
        Defective=("Condition", lambda s: (s == "Defective").sum())).reset_index()
    return cat, cls, shared, batch


def write_excel(path, df, cat, cls, batch, audit, near):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter as L
    wb = Workbook(); wb.remove(wb.active)
    F, H, HF = Font(name="Arial", size=10), PatternFill("solid", fgColor="1F3A5F"), Font(name="Arial", size=10, bold=True, color="FFFFFF")

    def sheet(name, data, widths=None):
        ws = wb.create_sheet(name)
        ws.append(list(data.columns))
        for r in data.itertuples(index=False):
            ws.append([None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in r])
        for row in ws.iter_rows():
            for c in row: c.font = F
        for c in ws[1]: c.font, c.fill, c.alignment = HF, H, Alignment(wrap_text=True, vertical="center")
        for i, col in enumerate(data.columns, 1):
            longest = max([len(str(col))] + [len(str(v)) for v in data[col].head(400)])
            ws.column_dimensions[L(i)].width = min(60, longest + 3)
        ws.freeze_panes = "A2"
        if len(data): ws.auto_filter.ref = ws.dimensions
        return ws

    s = wb.create_sheet("Summary")
    n = len(df) + 1
    M = lambda c: f"Image_Manifest!${c}$2:${c}${n}"
    s.append(["Check", "Value", "How it is counted"])
    s_rows = [
        ("Total images", f"=COUNTA({M('A')})", "Rows in Image_Manifest"),
        ("Normal images", f'=COUNTIF({M("E")},"normal")', "Defect_Class = normal"),
        ("Defective images", "=B2-B3", "Total minus normal"),
        ("Product categories", "=COUNTA(Categories!$A$2:$A$%d)" % (len(cat) + 1), "Rows in Categories"),
        ("Defect classes (category + type)", "=COUNTA(Defect_Classes!$A$2:$A$%d)" % (len(cls) + 1), "Rows in Defect_Classes"),
        ("Distinct defect names", int(df[df.Condition == "Defective"].Defect_Class.nunique()), "Same name in two categories counted once"),
        ("Masks available", f'=COUNTIF({M("H")},"Available")', "Mask_Availability = Available"),
        ("Defective images with no mask", f'=COUNTIFS({M("H")},"Missing",{M("E")},"<>normal")', "The real gap, if any"),
        ("Normal images with no mask", f'=COUNTIFS({M("H")},"Missing",{M("E")},"normal")', "Expected: nothing to outline"),
        ("Identifiable manufacturing batches", int((df.Batch_ID != NOT_PROVIDED).sum() and df[df.Batch_ID != NOT_PROVIDED].Batch_ID.nunique()), "Dataset has no batch metadata"),
        ("Images with Batch_ID = Not Provided", f'=COUNTIF({M("D")},"{NOT_PROVIDED}")', "Batch_ID column"),
        ("Exact duplicate images", int(audit["exact_duplicates"]), "Identical decoded pixels"),
        ("Near-duplicate pairs to review", len(near), "Rows in Near_Duplicates"),
        ("Annotations Pending", f'=COUNTIF({M("J")},"Pending")', "Annotation_Status = Pending"),
    ]
    for r in s_rows: s.append(r)
    for row in s.iter_rows():
        for c in row: c.font = F
    for c in s[1]: c.font, c.fill = HF, H
    for r in range(2, len(s_rows) + 2): s.cell(r, 2).number_format = "#,##0"
    for c, w in zip("ABC", (38, 12, 46)): s.column_dimensions[c].width = w

    sheet("Image_Manifest", df[REQUIRED])
    sheet("Extended_Manifest", df[["Image_ID"] + [c for c in df.columns if c not in REQUIRED and c != "Pixel_Hash"]])
    sheet("Categories", cat); sheet("Defect_Classes", cls); sheet("Batches", batch); sheet("Near_Duplicates", near)
    wb.save(path)


def write_report(path, audit, cat, cls, shared, near):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor
    a, d = audit, Document()
    sec = d.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2)
    for name, size in (("Normal", 11), ("Title", 22), ("Heading 1", 15), ("Heading 2", 12)):
        st = d.styles[name]; st.font.name = "Arial"; st.font.size = Pt(size)
        rf = st.element.get_or_add_rPr().get_or_add_rFonts()
        for k in list(rf.attrib):
            if "Theme" in k: del rf.attrib[k]
        for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"): rf.set(qn(k), "Arial")
        if name != "Normal": st.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F); st.paragraph_format.keep_with_next = True
    d.styles["Normal"].paragraph_format.space_after = Pt(7)

    def table(head, rows, widths, size=9):
        t = d.add_table(rows=1, cols=len(head)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for i, w in enumerate(widths): t.columns[i].width = Cm(w)
        for r_i, r in enumerate([head] + [list(r) for r in rows]):
            cells = t.rows[0].cells if r_i == 0 else t.add_row().cells
            for c, v, w in zip(cells, r, widths):
                c.width = Cm(w); p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(1)
                run = p.add_run(f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)); run.font.size = Pt(size)
                if r_i == 0:
                    run.bold = True; run.font.color.rgb = RGBColor(255, 255, 255)
                    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "1F3A5F")
                    c._tc.get_or_add_tcPr().append(sh)
        for row in t.rows:
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        d.add_paragraph().paragraph_format.space_after = Pt(2)
    P = d.add_paragraph
    B = lambda s: d.add_paragraph(s, style="List Bullet")
    H = lambda s, l=1: d.add_heading(s, l)

    d.add_heading("Week 01: Industrial Image Dataset and Annotation Audit", 0)
    P(f"The selected dataset is MVTec AD from Kaggle: {a['images']:,} images of {a['categories']} products, "
      f"{a['normal']:,} normal and {a['defective']:,} defective, in {a['defect_classes']} defect classes. "
      f"{a['defective_with_mask']:,} of {a['defective']:,} defective images have a segmentation mask, and "
      f"{a['pending']:,} annotations are pending.")
    P("Manufacturing batches could not be separated, because the dataset contains no batch metadata. "
      f"Every image is marked \"{NOT_PROVIDED}\"." if a["batches"] == 0 else f"{a['batches']} batches were identified.")

    H("1. Dataset source and selection")
    table(["Item", "Detail"], [
        ("Kaggle URL", KAGGLE_URL), ("Kaggle owner", "Innat (ipythonx)"),
        ("Original authors", "Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger (MVTec Software GmbH)"),
        ("Description", "Real photographs of objects and textures for industrial anomaly detection, with pixel-level defect masks"),
        ("License", "CC BY-NC-SA 4.0: non-commercial use only, credit the authors, share changes under the same license"),
        ("Kaggle version", "2 (updated 2022-02-20)")], (4, 12.6))
    P("The candidates were compared on 29 December 2026 from their Kaggle metadata, the first 200 files of each listing, and their published descriptions.")
    table(["Dataset on Kaggle", "Normal images", "Masks", "Batch data", "License on Kaggle", "Decision"], [
        ("MVTec AD\nipythonx/mvtec-ad", "Yes", "Pixel masks", "None", "CC BY-NC-SA 4.0", "Selected: most products and defect types, with masks"),
        ("VisA\ntensura3607/amazon-visa-anomaly", "Yes", "Pixel masks", "None found", "CC BY 4.0", "Runner-up. Use this if the project becomes commercial"),
        ("KolektorSDD\nechloeprice/kolektor-surface-defect-dataset", "Yes", "Label bitmaps", "Item folders only (kos01...)", "CC BY-NC-SA 4.0", "One product, 399 images; an item is not a batch"),
        ("NEU Surface Defect\nkaustubhdikshit/neu-surface-defect-database", "No", "None (box XML)", "None found", "Unknown", "No normal images or masks"),
        ("DAGM 2007\nmhskjelvareid/dagm-2007-competition-dataset-optical-inspection", "Yes", "Coarse labels", "None found", "CDLA-Sharing 1.0", "Rejected: images are synthetic"),
        ("Strip Steel\ncolabsss/strip-steel-surface-defect-dataset", "No", "None", "Batch_ID column, not usable", "CC0", "Rejected: see section 6")],
        (4.3, 1.7, 2.1, 2.5, 2.4, 3.8), 8)

    H("2. Dataset organization")
    P("Original filenames are kept. Original paths are in the Source_Image_Path and Source_Mask_Path columns of the extended manifest.")
    for line in ("<category>/batch_Not_Provided/normal/train/", "<category>/batch_Not_Provided/normal/test/",
                 "<category>/batch_Not_Provided/defective/<defect_class>/", "<category>/batch_Not_Provided/masks/<defect_class>/"):
        r = B("").add_run(line); r.font.name = "Consolas"; r.font.size = Pt(10)
    P("Normal images stay split into train and test because both folders reuse the same filenames, such as 000.png.")

    H("3. Dataset statistics")
    rows = [tuple(r) for r in cat.itertuples(index=False)]
    rows.append(("Total", *[int(cat[c].sum()) for c in cat.columns[1:]]))
    table(["Product", "Images", "Normal", "Defective", "Defect classes", "Masks"], rows, (4, 2.4, 2.4, 2.4, 2.8, 2.4))

    H("4. Defect classification report")
    P(f"There are {a['defect_classes']} classes when product and defect type are counted together, and "
      f"{a['distinct_defect_names']} distinct defect names. Median area is the share of the image covered by the mask.")
    table(["Product", "Defect class", "Description", "Images", "Median area %"],
          [(r.Product_Category, r.Defect_Class, r.Defect_Description, r.Images, f"{r.Median_Defect_Area_Percent:.2f}") for r in cls.itertuples()],
          (2.3, 3.8, 6.6, 1.7, 2.2), 8.5)

    H("5. Mask audit and annotation consistency")
    table(["Check", "Result"], [
        ("Mask files found", a["mask_files"]), ("Masks matched to an image", a["masks_available"]),
        ("Defective images with no mask", a["defective"] - a["defective_with_mask"]),
        ("Masks with no matching image", len(a["orphan_masks"])),
        ("Mask size differs from its image", a["issue_counts"].get("mask size differs from image", 0)),
        ("Empty masks", a["issue_counts"].get("mask is empty", 0)),
        ("Masks not strictly 0/255", a["issue_counts"].get("mask is not binary 0/255", 0)),
        ("Mask format", ", ".join(f"{k} ({v:,})" for k, v in a["mask_formats"].items())),
        ("Unreadable images", a["issue_counts"].get("image unreadable", 0)),
        ("Defective images in the train split", a["issue_counts"].get("defective image in the normal-only train split", 0)),
        ("Exact duplicate images", a["exact_duplicates"]),
        ("Near-duplicate pairs to review", len(near))], (9, 7.6))
    P(f"The {a['normal']:,} normal images also show Missing in Mask_Availability. That is expected, because they have no defect to "
      "outline. The Mask_Required column in the extended manifest separates the two cases.")
    P("Verified means the file opens, its folder label is valid and its mask passes every check above. It does not mean a person "
      "re-inspected each image; one example of each defect class was viewed.")
    if len(near):
        cross = int((near.Split_A != near.Split_B).sum())
        P(f"Near-duplicate pairs differ by less than {NEAR_DUP_MAD} grey levels on average after resizing to {NEAR_DUP_SIZE} x {NEAR_DUP_SIZE}. "
          f"Of the {len(near):,} pairs, {cross:,} have one image in train and the other in test. They are listed in near_duplicates.csv; none were removed.")
        P("Five pairs were viewed. pill_type 002 and 004 show the same physical pill photographed twice, so keep them in the same split. "
          "The four capsule pairs show different capsules in the same position. The other pairs still need a look. "
          "Repeat photos that are shifted or rotated would not be caught by this check.")
    H("Label naming", 2)
    P("The names already follow one style (lower case with underscores), so only good was changed, to normal. "
      "Original labels are kept in Original_Label. Three points matter for training:")
    B("The same name can mean different things. For example, rough is an abraded surface on tile but damaged teeth on zipper. Use product and class together as the label.")
    B("combined (cable, pill, wood, zipper) means several defects in one image, and the dataset does not say which.")
    B("toothbrush has a single generic class, defective.")
    table(["Shared name", "Products", "Used in"], [tuple(r) for r in shared.itertuples(index=False)], (4.2, 2.2, 10.2))

    H("6. Manufacturing batch identification")
    e = a["batch_evidence"]
    P(f"The pipeline searched {e['images_checked']:,} image names and embedded PNG text fields, plus {e['documents_checked']} readme and license files, "
      f"for the words batch, lot, serial or production run. Matches: {len(e['image_or_folder_names'])} in names, "
      f"{len(e['png_text_fields'])} in PNG text and {len(e['documents'])} in documents.")
    table(["Result", "Value"], [("Identifiable manufacturing batches", a["batches"]),
                                (f"Images marked {NOT_PROVIDED}", a["images"] if a["batches"] == 0 else 0)], (9, 7.6))
    P("The one candidate that advertises batch IDs, the Strip Steel dataset, was downloaded and rejected. Its Batch_ID values are row numbers "
      "(B0000 to B1999), it has 2,000 records for 1,800 images, and no column links a record to an image. Its image folder is named as the public NEU set.")
    P("Batch-wise splitting is therefore not possible with this data. If the project requires it, the batch IDs must come from the factory that supplies the images.")

    H("7. Final validation")
    table(["Requirement", "Result"], [
        ("Total images", a["images"]), ("Published MVTec AD total", f"{PUBLISHED_IMAGE_TOTAL:,} ({'matches' if a['images'] == PUBLISHED_IMAGE_TOTAL else 'DOES NOT MATCH'})"),
        ("Normal / defective", f"{a['normal']:,} / {a['defective']:,}"), ("Product categories", a["categories"]),
        ("Defect classes", a["defect_classes"]), ("Segmentation masks available", a["masks_available"]),
        ("Missing masks (defective images)", a["defective"] - a["defective_with_mask"]),
        ("Identifiable batches", a["batches"]), ("Exact duplicates", a["exact_duplicates"]),
        ("Incomplete annotations (Pending)", a["pending"])], (9, 7.6))

    H("References")
    P("Bergmann P, Fauser M, Sattlegger D, Steger C. MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. CVPR 2019, 9584-9592.")
    P("Bergmann P, Batzner K, Fauser M, Sattlegger D, Steger C. The MVTec Anomaly Detection Dataset. International Journal of Computer Vision 2021;129:1038-1059. doi:10.1007/s11263-020-01400-4")
    d.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="extracted MVTec AD folder; omit to download from Kaggle")
    ap.add_argument("--out", default="week01_output")
    ap.add_argument("--no-organize", action="store_true", help="skip creating organized_dataset/")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    o = ap.parse_args()
    root, out = find_root(o.source or download()), Path(o.out)
    out.mkdir(parents=True, exist_ok=True)

    items, info, masks, minfo = scan(root, o.workers)
    df, thumbs, orphans = build(root, items, info, masks, minfo)
    log("Checking duplicates")
    exact, near, nearest = find_duplicates(df, thumbs)
    ev = find_batch_evidence(root, items, info)
    cat, cls, shared, batch = tables(df)
    bad = df[df.Condition == "Defective"]
    audit = dict(
        kaggle_url=KAGGLE_URL, images=len(df), normal=int((df.Condition == "Normal").sum()), defective=len(bad),
        categories=int(df.Product_Category.nunique()), defect_classes=len(cls), distinct_defect_names=int(bad.Defect_Class.nunique()),
        mask_files=len(masks), masks_available=int((df.Mask_Availability == "Available").sum()),
        defective_with_mask=int((bad.Mask_Availability == "Available").sum()), orphan_masks=orphans,
        mask_formats=df[df.Mask_Format != ""].Mask_Format.value_counts().to_dict(),
        batches=int(df[df.Batch_ID != NOT_PROVIDED].Batch_ID.nunique()), batch_evidence=ev,
        exact_duplicates=len(exact), near_duplicate_pairs=len(near), closest_pair_by_category=nearest,
        pending=int((df.Annotation_Status == "Pending").sum()),
        issue_counts=dict(collections.Counter(i for s in df.Issues if s for i in s.split("; "))))
    if not o.no_organize:
        n, wrong = organise(df, root, out)
        audit["organized_files"], audit["organized_size_mismatches"] = n, wrong

    ext = df.drop(columns="Pixel_Hash")
    csv = dict(index=False, encoding="utf-8")
    df[REQUIRED].to_csv(out / "image_manifest.csv", **csv)
    ext.to_csv(out / "image_manifest_extended.csv", **csv)
    bad[["Image_ID", "Source_Image_Path", "Source_Mask_Path", "Mask_Availability", "Mask_Format",
         "Defect_Area_Percent", "Annotation_Status", "Issues"]].to_csv(out / "mask_audit.csv", **csv)
    cls.to_csv(out / "defect_classes.csv", **csv); batch.to_csv(out / "batch_summary.csv", **csv)
    near.to_csv(out / "near_duplicates.csv", **csv)
    (out / "validation_summary.json").write_text(json.dumps(audit, indent=2))
    write_excel(out / "image_manifest.xlsx", df, cat, cls, batch, audit, near)
    write_report(out / "week01_report.docx", audit, cat, cls, shared, near)
    log(json.dumps({k: v for k, v in audit.items() if k != "batch_evidence"}, indent=1))
    log(f"Done. Outputs are in {out.resolve()}")


if __name__ == "__main__":
    main()
