"""PHASE 8 - Final PDF report. Every number is read from the result files.
Run alone:  python week02/generate_week02_report.py
"""
from io import BytesIO

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import CondPageBreak, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from common import AUG_PER_DEFECT, AUG_PER_NORMAL, DATA, IMAGE_SIZE, INTERPOLATION, LIGHTING_METHOD, OUT, SPLITS, log
from defect_augmentation import MIN_CHANGE, MIN_KEPT, MIN_VISIBILITY, RULES
from mask_alignment import MAX_SHIFT, MIN_MATCH

NAVY = colors.HexColor("#1F3A5F")
B = ParagraphStyle("b", fontName="Helvetica", fontSize=10, leading=14, spaceAfter=6)
S = ParagraphStyle("s", parent=B, fontSize=8, leading=10, spaceAfter=0)
SH = ParagraphStyle("sh", parent=S, fontName="Helvetica-Bold", textColor=colors.white)
H = ParagraphStyle("h", parent=B, fontName="Helvetica-Bold", fontSize=14, leading=18, spaceBefore=10, textColor=NAVY, keepWithNext=1)
T = ParagraphStyle("t", parent=H, fontSize=20, leading=25, spaceBefore=0)
LIGHT = {"original": "No correction", "hist_eq": "Histogram equalization", "clahe": "CLAHE", "gamma": "Gamma"}


def table(head, rows, widths):
    t = Table([[Paragraph(str(x), SH) for x in head]] + [[Paragraph(str(x), S) for x in r] for r in rows],
              colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C2CC")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return KeepTogether([t, Spacer(1, 9)]) if len(rows) < 25 else t


def picture(name, width=17, max_h=22, folder=OUT):
    w, h = PILImage.open(folder / name).size
    k = min(width / w, max_h / h)
    small = BytesIO()                                         # JPEG copy, so the PDF stays small
    PILImage.open(folder / name).convert("RGB").save(small, "JPEG", quality=88)
    small.seek(0)
    return Image(small, w * k * cm, h * k * cm)


def run():
    rd = lambda n: pd.read_csv(OUT / n, keep_default_na=False)
    sizes, interp, light = rd("resize_size_comparison.csv"), rd("resize_interpolation_comparison.csv"), rd("lighting_comparison.csv")
    ver, spl = rd("augmentation_verification.csv"), rd("batch_split_verification.csv")
    parts = pd.read_csv(SPLITS / "all_partitions.csv", keep_default_na=False)
    meta = pd.read_csv(DATA / "processed" / "augmentation_metadata.csv", keep_default_na=False)
    n_def = int((parts.Defect_Class != "normal").sum())
    P = lambda s, st=B: Paragraph(s, st)
    sz, L = sizes.set_index("Setting"), light.set_index("Method")
    fails = int((ver.Status == "FAIL").sum())
    pp = rd("preprocessing_summary.csv"); worse = pp[pp.Brightness_Std_After > pp.Brightness_Std_Before].Product_Category.tolist()
    real = parts.Batch_ID.ne("Not Provided").any()
    vis = pd.to_numeric(ver.Visibility)
    e = [P("Week 02: Image Normalization, Lighting Correction, Augmentation and Splitting", T),
         P(f"All {len(parts):,} MVTec AD images and {n_def:,} masks from Week 01 were resized to {IMAGE_SIZE} x {IMAGE_SIZE} and corrected with "
           f"<b>{LIGHT[LIGHTING_METHOD].lower()}</b>. {len(ver):,} augmented training images were created; {len(ver) - fails:,} passed every check and {fails:,} failed."),
         P("<b>The split is not batch-disjoint.</b> MVTec AD contains no manufacturing batch IDs, so batch separation can be neither made nor tested. "
           "Similarity-group splitting was used instead: look-alike images stay in one partition (section 6)." if not real else "Real batch IDs were found and used for the split (section 6)."),
         P("1. Image size", H),
         P("Every original is square (700 to 1024 pixels), so resizing causes no stretching. Masks use nearest-neighbour and stay strictly 0/255. "
           "The table covers every defective image. A Vision Transformer usually reads patches of 16 x 16 pixels, so a defect narrower than 16 pixels is smaller than one patch."),
         table(["Size", "Median defect area (px)", "Smallest defect (px)", "Defects lost completely", "Defects under 16 px wide"],
               [(r.Setting, f"{r.Median_Defect_Pixels:,.0f}", f"{r.Smallest_Defect_Pixels:,}", r.Images_Defect_Vanished,
                 f"{r.Images_Defect_Under_16px_Wide} of {n_def:,}") for r in sizes.itertuples()], (2.8, 3.6, 3.4, 3.6, 3.6)),
         P(f"<b>Choice: {IMAGE_SIZE} x {IMAGE_SIZE}.</b> No defect disappears at any size, but at 224 x 224 there are {sz.Images_Defect_Under_16px_Wide['224x224']} defects under "
           f"16 pixels wide, compared with {sz.Images_Defect_Under_16px_Wide['512x512']} at 512 x 512. The cost is memory: 512 x 512 has 5.2 times as many pixels as 224 x 224, "
           "and most pretrained ViT models expect 224, so their position embeddings must be interpolated or the image cut into tiles in Week 03."),
         P("2. Interpolation", H),
         P("Images were shrunk, enlarged again and compared with the original. Higher is better. This used 3 images from each defect class."),
         table(["Size", "Method", "PSNR, whole image (dB)", "PSNR, defect only (dB)", "SSIM"],
               [(r.Setting, r.Interpolation, f"{r.PSNR_dB:.2f}", f"{r.Defect_PSNR_dB:.2f}", f"{r.SSIM:.4f}") for r in interp.itertuples()], (3, 3, 4, 4, 3)),
         P(f"<b>Choice: {INTERPOLATION}.</b> Area gives the best defect PSNR at 224 and 256. At 512 bicubic is ahead by a small margin, but area averages all "
           "source pixels and cannot create bright or dark halos at edges, so it is the safer single choice."),
         picture("image_resize_comparison.png", max_h=20),
         P("3. Lighting correction", H),
         P(f"Each method was measured on all {n_def:,} defective images and the same number of normal ones. Only brightness is changed, never hue. "
           "Defect contrast is the colour difference between the defect and its surroundings, divided by the surrounding noise. "
           "Weakened means that this contrast fell by more than 20%."),
         table(["Method", "Brightness variation (lower is more even)", "Noise", "SSIM to original", "Median defect contrast", "Defects weakened"],
               [(LIGHT[r.Method], f"{r.Brightness_Variation:.2f}", f"{r.Noise:.2f}", f"{r.SSIM_To_Original:.3f}", f"{r.Median_Defect_CNR:.3f}",
                 f"{r.Defects_Weakened_Percent:.1f}%") for r in light.itertuples()], (4, 3.6, 1.8, 2.5, 2.6, 2.5)),
         P(f"<b>Choice: gamma.</b> It lowers image-to-image brightness variation from {L.Brightness_Variation['original']:.2f} to {L.Brightness_Variation['gamma']:.2f} and weakens "
           f"{L.Defects_Weakened_Percent['gamma']:.1f}% of defects. Histogram equalization gives the most even brightness but weakens {L.Defects_Weakened_Percent['hist_eq']:.0f}% of defects and "
           f"multiplies noise by {L.Noise['hist_eq'] / L.Noise['original']:.1f}. CLAHE weakens {L.Defects_Weakened_Percent['clahe']:.0f}% and nearly doubles noise."),
         P("The benefit is modest, because MVTec AD was photographed under controlled lighting. The uncorrected images are kept in data/processed/resized, so train on both in "
           "Week 03 to see whether correction really helps. Gamma changes overall brightness; it does not remove shadows or uneven light within one image. "
           + (f"It made brightness more even for {len(pp) - len(worse)} of {len(pp)} products, but less even for {', '.join(worse)}." if worse else "")),
         picture("lighting_correction_comparison.png", max_h=21),
         P("4. Augmentation", H),
         P(f"Only training images were augmented, so no version of a validation or test image can reach the model. Each defective image has up to {AUG_PER_DEFECT} new versions. "
           f"For each product, up to as many normal images were also augmented ({AUG_PER_NORMAL} each), so the model cannot learn that \"augmented\" means \"defective\"."),
         P("Flips, rotation, shift, scale (92 to 108%) and crop-and-resize (85 to 95%) are combined into one matrix, applied to the image and its mask alike. "
           "Brightness and contrast (up to 12%), gamma (0.85 to 1.15) and mild Gaussian noise are applied to the image only. The geometric rules differ by product:"),
         table(["Product", "Flip left-right", "Flip up-down", "Rotation", "Shift", "Reason"],
               [(k, "Yes" if a else "No", "Yes" if b else "No", f"up to {c} deg", f"up to {d:.0%}", why) for k, (a, b, c, d, why) in RULES.items()], (2.4, 2.3, 2.3, 2.4, 2, 5.6)),
         picture("augmentation_samples.png"),
         CondPageBreak(10 * cm), P("5. Defect preservation and mask alignment", H),
         P("Every saved file was opened again and checked. The image and the mask were each moved back and compared with their own original, so a mismatch between them would show.")]
    rows = []
    for c, d in [("Size_OK", f"Image and mask are {IMAGE_SIZE} x {IMAGE_SIZE}"), ("Mask_OK", "Mask is not empty and strictly 0/255"),
                 ("Mask_Aligned", f"Mask outline is within {MAX_SHIFT} px of the correct position"), ("Image_Aligned", f"Image fits within {MAX_SHIFT} px"),
                 ("Defect_Kept", f"At least {MIN_KEPT:.0%} of the defect is still in the picture"), ("Defect_Visible", f"Defect visibility at least {MIN_VISIBILITY:.0%} of the original, and same pattern (match at least {MIN_MATCH})"),
                 ("Not_Duplicate", f"Not identical to another image, and changed by at least {MIN_CHANGE:.0f} grey levels"), ("From_Train_Only", "Source image is in the training partition")]:
        v = ver[c].astype(str); rows.append((d, f"{(v == 'True').sum():,}", f"{(v == 'False').sum():,}", f"{(v == 'Not applicable').sum():,}"))
    e += [table(["Check", "Passed", "Failed", "Not applicable (normal image)"], rows, (9, 2.2, 2.2, 3.6)),
          P(f"Defect visibility after augmentation has a median of {vis.median():.0%} of the original, with a lowest value of {vis.min():.0%}. "
            f"While creating the images, {(meta.Tries > 1).sum():,} needed a second or later try, because the first settings cut off or hid the defect, or changed the image too little. "
            "These are measurements of pixels; only the samples shown in this report were viewed."),
          picture("mask_alignment_verification.png"),
          CondPageBreak(9 * cm), P("6. Splitting and batch verification", H),
          table(["Check", "Result", "Status", "Note"], [(r.Check, r.Result, r.Status, r.Note) for r in spl.itertuples()], (6.3, 2.8, 3, 4.9)),
          P(f"<b>Is there another valid grouping variable?</b> None that represents production. The MVTec train/test folders describe how the benchmark was built, file numbers only give an order, and an "
            "embedded resolution tag is the same for every image of a product. The similarity groups are calculated from the pictures (pHash plus a detail comparison). They prevent repeat photos of the same item or surface "
            "from crossing partitions, but they are not batches. Items turned by a large angle between photos can still be missed. See review_output/week01_week02_review_corrections.pdf."),
          P("If the factory supplies batch IDs, put them in the Batch_ID column of the Week 01 extended manifest and run again. batch_splitting.py then keeps each batch in one partition and tests it."),
          picture("dataset_split_distribution.png", width=14),
          P("7. Limitations", H)]
    small = parts[parts.Defect_Class != "normal"].groupby(["Class_Key", "Partition"]).size().unstack()
    for s in [f"<b>Few test examples per class.</b> The smallest defect class has {int(small.sum(axis=1).min())} images, so some classes have only {int(small.test.min())} in the test set. Use grouped results or cross-validation for them.",
              "<b>Not the official benchmark split.</b> MVTec AD's own split puts only normal images in training. Results from this split cannot be compared with published MVTec AD scores.",
              "<b>Augmentation adds no new defects.</b> It shows the same defects in new positions, so it does not replace more real examples.",
              "<b>Filled edges.</b> Rotation and shifting leave empty edges. They are filled by continuing a plain background, or by mirroring where the product fills the frame. The mask is filled the same way, so a repeated piece of a defect is still labelled.",
              "<b>License.</b> MVTec AD is CC BY-NC-SA 4.0: non-commercial use, credit required (Bergmann et al., CVPR 2019 and IJCV 2021)."]:
        e.append(P("&bull; " + s, ParagraphStyle("l", parent=B, leftIndent=12, firstLineIndent=-8)))

    def footer(c, d):
        c.setFont("Helvetica", 8); c.setFillColor(colors.grey); c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {d.page}")
    SimpleDocTemplate(str(OUT / "week02_final_report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                      bottomMargin=1.8 * cm, title="Week 02 Final Report").build(e, onFirstPage=footer, onLaterPages=footer)
    log.info("Saved week02_final_report.pdf")


if __name__ == "__main__":
    run()
