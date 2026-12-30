"""Run all of Week 02 in order, including the review corrections.   python week02/main.py

The split comes before augmentation on purpose: only training images may be augmented.
"""
import hashlib
import shutil
import sys
import time

import augmentation_validation
import dataset_splitting
import defect_augmentation
import generate_week02_report
import image_normalization
import leakage_verification
import lighting_correction
import review_reports
import similarity_analysis
import update_deliverables
import visualization
from common import AUGMENTED, DATA, IMAGE_SIZE, LIGHTING, MASKS, OUT, PROJECT, RAW, RESIZED, REVIEW, SPLITS, WEEK01, load_manifest, log, parallel

DELIVERABLES = ["image_resize_comparison.png", "lighting_correction_comparison.png", "augmentation_samples.png",
                "mask_alignment_verification.png", "dataset_split_distribution.png", "preprocessing_summary.csv",
                "augmentation_verification.csv", "batch_split_verification.csv", "week02_final_report.pdf"]
REVIEW_FILES = ["updated_image_manifest.csv", "updated_image_manifest.xlsx", "similarity_analysis.csv", "similarity_group_report.csv",
                "similarity_split_report.csv", "batch_id_limitation_report.pdf", "leakage_verification_report.csv", "updated_dataset_summary.txt",
                "week01_week02_review_corrections.pdf"]
WEEK01_FILES = ["image_manifest.csv", "image_manifest.xlsx", "batch_verification_report.csv", "annotation_consistency_report.csv", "dataset_summary.txt"]


def inspect(m):
    """PHASE 1 - Show what Week 01 left us."""
    bad = m[m.Defect_Class != "normal"]
    log.info("Images %d | normal %d | defective %d | products %d | defect classes %d | masks %d", len(m), len(m) - len(bad), len(bad),
             m.Product_Category.nunique(), bad.Class_Key.nunique(), (m.Mask_Path != "").sum())
    log.info("Image sizes: %s", ", ".join(sorted({f"{w}x{h}" for w, h in zip(m.Width, m.Height)})))
    real = m[m.Batch_ID != "Not Provided"]
    log.info("Images with a real batch ID: %d", len(real))
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    (DATA / "raw" / "README.txt").write_text(
        f"The original images stay in {RAW.relative_to(PROJECT).as_posix()} and are never changed.\n"
        "They are not copied here, to save about 5 GB.\n", encoding="utf-8")


def final_check(m, meta):
    log.info("Final check")
    ok = True

    def test(name, good, detail=""):
        nonlocal ok
        ok &= bool(good); log.info("[%s] %s %s", "PASS" if good else "FAIL", name, detail)
    want = [OUT / f for f in DELIVERABLES] + [REVIEW / f for f in REVIEW_FILES] + [WEEK01 / f for f in WEEK01_FILES]
    missing = [f.name for f in want if not f.is_file() or f.stat().st_size == 0]
    test(f"All {len(want)} deliverables exist", not missing, str(missing) if missing else "")
    n = lambda d: sum(1 for _ in d.rglob("*.png"))
    test("Resized images", n(RESIZED) == len(m), n(RESIZED)); test("Lighting-corrected images", n(LIGHTING) == len(m), n(LIGHTING))
    test("Resized masks", n(MASKS) == (m.Mask_Path != "").sum(), n(MASKS))
    want = len(meta) + (meta.Aug_Mask_Path != "").sum()
    test("Augmented images and masks", n(AUGMENTED) == want, n(AUGMENTED))
    test("Split files", all((SPLITS / p / f"{p}.csv").is_file() for p in ("train", "validation", "test")))
    same = parallel(lambda r: hashlib.sha256((RAW / r.Image_Path).read_bytes()).hexdigest() == r.SHA256, m.itertuples())
    test("Original images unchanged", all(same), f"{sum(same)} of {len(m)}")
    return ok


def main():
    t = time.time()
    m = load_manifest()
    inspect(m)
    free, need = shutil.disk_usage(PROJECT).free / 1e9, 6 * (IMAGE_SIZE / 512) ** 2
    if free < need and not RESIZED.is_dir():
        sys.exit(f"Not enough disk space: {free:.1f} GB free, about {need:.1f} GB needed. Set IMAGE_SIZE = 256 in week02/common.py to use about a quarter.")
    for d in (RESIZED, LIGHTING, MASKS, AUGMENTED):           # remove results of an earlier run
        shutil.rmtree(d, ignore_errors=True)
    log.info("STEP 1: resize");             image_normalization.compare(m); image_normalization.process_all(m)
    log.info("STEP 2: lighting");           lighting_correction.compare(m); lighting_correction.process_all(m)
    log.info("STEP 3: similarity groups");  similarity_analysis.run(m)
    log.info("STEP 4: split");              parts, _ = dataset_splitting.run(m)
    log.info("STEP 5: augment");            meta = defect_augmentation.run(parts)
    log.info("STEP 6: check augmentation"); augmentation_validation.run(meta, parts)
    log.info("STEP 7: figures");            visualization.run(m, meta, parts)
    log.info("STEP 8: report");             generate_week02_report.run()
    log.info("STEP 9: leakage check");      leak = leakage_verification.run()
    log.info("STEP 10: update Week 01 files"); update_deliverables.run(m)
    log.info("STEP 11: review reports");    review_reports.run()
    ok = final_check(m, meta)
    if (leak.Status == "FAIL").any():
        log.info("[FAIL] Leakage check: see review_output/leakage_verification_report.csv"); ok = False
    log.info("%s in %.1f minutes. Results: %s", "WEEK 02 COMPLETE" if ok else "WEEK 02 HAS PROBLEMS (see FAIL lines)", (time.time() - t) / 60, OUT)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as err:
        log.exception("Stopped: %s", err)
        sys.exit(1)
