"""PHASE 5 - Check every augmented image from the files on disk.

Run alone:  python week02/augmentation_validation.py
"""
import hashlib

import cv2
import numpy as np
import pandas as pd

from common import AUGMENTED, DATA, IMAGE_SIZE, LIGHTING, MASKS, OUT, SPLITS, log, parallel, read_image, read_mask
from defect_augmentation import MIN_CHANGE, MIN_KEPT, MIN_VISIBILITY, change, defect_kept, visibility
from mask_alignment import MAX_SHIFT, MIN_MATCH, defect_match, image_shift, outline_error

CHECKS = ["Size_OK", "Mask_OK", "Mask_Aligned", "Image_Aligned", "Defect_Kept", "Defect_Visible", "Not_Duplicate", "From_Train_Only"]


def check_one(r):
    out = dict(Aug_ID=r.Aug_ID, Source_Image_ID=r.Source_Image_ID, Product_Category=r.Product_Category,
               Defect_Class=r.Defect_Class, Transforms=r.Transforms, **{c: False for c in CHECKS}, Error="")
    try:
        img, src = read_image(AUGMENTED / r.Aug_Image_Path), read_image(LIGHTING / r.Source_Image_Path)
        M = np.array([r.M0, r.M1, r.M2, r.M3, r.M4, r.M5]).reshape(2, 3)
        out["_hash"], out["_src"] = hashlib.sha256(img.tobytes()).hexdigest(), hashlib.sha256(src.tobytes()).hexdigest()
        out["Size_OK"] = img.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
        mask = None
        if r.Aug_Mask_Path:
            raw = cv2.imdecode(np.fromfile(str(AUGMENTED / r.Aug_Mask_Path), np.uint8), cv2.IMREAD_UNCHANGED)
            mask = read_mask(MASKS / r.Source_Mask_Path)
            out["Size_OK"] &= raw is not None and raw.shape == (IMAGE_SIZE, IMAGE_SIZE)
            out["Mask_OK"] = bool(raw.any() and set(np.unique(raw)) <= {0, 255})
            out["Outline_Error_px"] = outline_error(mask, raw, M); out["Kept"] = defect_kept(mask, M)
            out["Visibility"] = visibility(src, mask, img, raw) if raw.any() else 0.0
            out["Mask_Aligned"], out["Defect_Kept"] = out["Outline_Error_px"] <= MAX_SHIFT, out["Kept"] >= MIN_KEPT
            out["Defect_Match"] = defect_match(src, img, mask, M)
            out["Defect_Visible"] = out["Visibility"] >= MIN_VISIBILITY * 0.99 and out["Defect_Match"] >= MIN_MATCH
        else:                                                    # normal image: no defect to check
            for c in ("Mask_OK", "Mask_Aligned", "Defect_Kept", "Defect_Visible"): out[c] = "Not applicable"
        out["Change_From_Source"] = change(src, img)
        out["Image_Shift_px"], out["Image_Match"] = image_shift(src, img, M, mask)
        out["Image_Aligned"] = out["Image_Shift_px"] <= MAX_SHIFT and out["Image_Match"] >= MIN_MATCH
    except Exception as e:                                       # record the problem and continue
        out["Error"] = f"{type(e).__name__}: {e}"
    return out


def run(meta, partitions):
    log.info("Checking %d augmented images", len(meta))
    d = pd.DataFrame(parallel(check_one, meta.itertuples(), "checked"))
    train = set(partitions[partitions.Partition == "train"].Image_ID)
    d["From_Train_Only"] = d.Source_Image_ID.isin(train)
    d["Not_Duplicate"] = ~d._hash.duplicated(keep=False) & (d._hash != d._src) & d._hash.notna() & (d.get("Change_From_Source", pd.Series(0, d.index)) >= MIN_CHANGE * 0.99)
    d["Status"] = np.where((d[CHECKS] != False).all(axis=1) & (d.Error == ""), "PASS", "FAIL")      # noqa: E712
    d = d.drop(columns=["_hash", "_src"]).round(4)
    d.to_csv(OUT / "augmentation_verification.csv", index=False)
    summary = pd.DataFrame([dict(Check=c, Passed=int((d[c] == True).sum()), Failed=int((d[c] == False).sum()),        # noqa: E712
                                 Not_Applicable=int((d[c] == "Not applicable").sum())) for c in CHECKS])
    log.info("Augmentation checks:\n%s", summary.to_string(index=False))

    # Only images that passed everything enter the training list.
    ok = meta[meta.Aug_ID.isin(d[d.Status == "PASS"].Aug_ID)]
    tr = partitions[partitions.Partition == "train"]
    a = pd.DataFrame(dict(Image_ID=tr.Image_ID, Source_Image_ID=tr.Image_ID, Image_File="data/processed/lighting_corrected/" + tr.Image_Path,
                          Mask_File=np.where(tr.Mask_Path != "", "data/processed/masks/" + tr.Mask_Path, ""),
                          Class_Key=tr.Class_Key, Similarity_Group_ID=tr.Similarity_Group_ID, Augmented="No"))
    b = pd.DataFrame(dict(Image_ID=ok.Aug_ID, Source_Image_ID=ok.Source_Image_ID, Image_File="data/processed/augmented/" + ok.Aug_Image_Path,
                          Mask_File=np.where(ok.Aug_Mask_Path != "", "data/processed/augmented/" + ok.Aug_Mask_Path, ""),
                          Class_Key=ok.Class_Key, Similarity_Group_ID=ok.Similarity_Group_ID, Augmented="Yes"))
    pd.concat([a, b]).to_csv(SPLITS / "train" / "train_with_augmented.csv", index=False)
    log.info("PASS %d, FAIL %d (failed images are left out of train_with_augmented.csv)", (d.Status == "PASS").sum(), (d.Status == "FAIL").sum())
    return d, summary


if __name__ == "__main__":
    run(pd.read_csv(DATA / "processed" / "augmentation_metadata.csv", keep_default_na=False),
        pd.read_csv(SPLITS / "all_partitions.csv", keep_default_na=False))
