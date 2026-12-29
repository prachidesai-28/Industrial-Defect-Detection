#!/usr/bin/env python3
"""Check a finished local run. Reads the real files on disk, not just the manifest.

  python verify_local.py                 # checks week01_output
  python verify_local.py --out folder    # checks another output folder
"""
import argparse, hashlib, sys
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw

# Fingerprint of all 5,354 images in Kaggle version 2 of ipythonx/mvtec-ad
EXPECTED = "aa74f0614358d5b6"
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="week01_output")
out = Path(ap.parse_args().out); data = out / "organized_dataset"
failed = 0


def check(name, got, want):
    global failed
    ok = got == want; failed += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {got}" + ("" if ok else f"  (expected {want})"), flush=True)


files = ["image_manifest.csv", "image_manifest.xlsx", "image_manifest_extended.csv", "mask_audit.csv", "defect_classes.csv",
         "batch_summary.csv", "near_duplicates.csv", "validation_summary.json", "week01_report.docx"]
check("Output files present", sum((out / f).is_file() for f in files), len(files))
if not (out / "image_manifest.csv").is_file(): sys.exit("Run week01_pipeline.py first.")
if not data.is_dir(): sys.exit("organized_dataset is missing. Run week01_pipeline.py without --no-organize.")
m = pd.read_csv(out / "image_manifest.csv", keep_default_na=False)
bad = m[m.Defect_Class != "normal"]
masks = [p for p in m.Mask_Path if p]
check("Images in manifest", len(m), 5354)
check("Normal images", len(m) - len(bad), 4096)
check("Defective images", len(bad), 1258)
check("Product categories", m.Product_Category.nunique(), 15)
check("Defect classes", len(bad.groupby(["Product_Category", "Defect_Class"])), 73)
check("Image files on disk", sum((data / p).is_file() for p in m.Image_Path), 5354)
check("Mask files on disk", sum((data / p).is_file() for p in masks), 1258)
check("Batch_ID values", sorted(m.Batch_ID.unique()), ["Not Provided"])
print("Comparing every image with the Kaggle original (about a minute)...", flush=True)
h = hashlib.sha256()
for i, p in sorted(zip(m.Image_ID, m.Image_Path)):
    f = data / p
    h.update(f"{i}:{hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else 'missing'}\n".encode())
check("Image contents match Kaggle", h.hexdigest()[:16], EXPECTED)

picks = [g.iloc[0] for _, g in bad[bad.Mask_Path != ""].groupby("Product_Category")]
W, T = 5, 240
sheet = Image.new("RGB", (W * T, -(-len(picks) // W) * (T + 20)), "white"); d = ImageDraw.Draw(sheet)
for n, r in enumerate(picks):
    if not ((data / r.Image_Path).is_file() and (data / r.Mask_Path).is_file()): continue
    im = Image.open(data / r.Image_Path).convert("RGB").resize((T - 8, T - 8))
    mk = Image.open(data / r.Mask_Path).convert("L").resize(im.size).point(lambda v: 110 if v else 0)
    im.paste(Image.new("RGB", im.size, (255, 0, 0)), (0, 0), mk)
    x, y = n % W * T, n // W * (T + 20)
    d.text((x + 4, y + 3), f"{r.Product_Category} / {r.Defect_Class}", fill="black"); sheet.paste(im, (x + 4, y + 18))
sheet.save(out / "verification_preview.png")
print(f"Preview saved: {out / 'verification_preview.png'} (red = the mask over the defect)")
print("\nALL CHECKS PASSED" if not failed else f"\n{failed} CHECK(S) FAILED")
sys.exit(bool(failed))
