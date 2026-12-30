"""REVIEW FIX - The two PDF reports. Every number is read from the result files.
Run alone:  python week02/review_reports.py
"""
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import CondPageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer

from common import OUT, REVIEW, SPLITS, WEEK01, log
from generate_week02_report import B, H, T, picture, table
from similarity_analysis import DETAIL_THRESHOLD, PHASH_CANDIDATE, PHASH_NEAR_IDENTICAL, SPECKLE_THRESHOLD

CODE = ParagraphStyle("code", fontName="Courier", fontSize=8, leading=10.5, backColor=colors.HexColor("#F1F4F6"), borderPadding=6, spaceBefore=6, spaceAfter=12)
FEEDBACK = ("The dataset lacks manufacturing batch IDs, so a true batch-disjoint split cannot be verified. Clearly document this limitation and explain why "
            "similarity-group splitting was used as an alternative. Also, explain how you would prevent batch leakage across train, validation, and test sets if "
            "batch IDs become available.")
THREE = [("Manufacturing batch ID", "Which production run made the item", "The factory", "Not Provided"),
         ("Similarity group (SIM_...)", "Which pictures look alike", "Calculated from the pictures", "Available for every image"),
         ("Partition", "Whether an image is used for training, validation or testing", "Chosen for this project", "Available for every image")]
SNIPPET = """from sklearn.model_selection import GroupShuffleSplit

# groups = the real batch ID of every image
outer = GroupShuffleSplit(n_splits=300, train_size=0.70, random_state=42)
for train, rest in outer.split(images, classes, groups):
    inner = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=42)
    val, test = next(inner.split(rest, classes[rest], groups[rest]))
    # score the class balance and keep the best of the 300 allocations

# proof: every batch must be in exactly one partition
assert (table.groupby("Batch_ID").Partition.nunique() == 1).all()"""


def P(s, st=B): return Paragraph(s, st)
def bullets(xs): return [P("&bull; " + x, ParagraphStyle("l", parent=B, leftIndent=12, firstLineIndent=-8, spaceAfter=4)) for x in xs]


def build(name, title, e):
    def footer(c, d):
        c.setFont("Helvetica", 8); c.setFillColor(colors.grey); c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {d.page}")
    SimpleDocTemplate(str(REVIEW / name), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title=title).build([P(title, T)] + e, onFirstPage=footer, onLaterPages=footer)
    log.info("Saved %s", name)


def investigation(inv):
    return table(["Where we looked", "Items", "Batch references", "Finding"],
                 [(r.Source_Checked, f"{r.Items_Checked:,}", r.Batch_References_Found, r.Finding) for r in inv.itertuples()], (4.8, 1.7, 2.3, 8.2))


def future():
    return [P("The method is in <b>week02/batch_splitting.py</b> and has been tested with made-up TEST batches. It is not used for the current partitions."),
            *bullets(["<b>Read</b> the real batch ID of every image from factory records. The program stops if any image has none, or if a SIM_ group is offered as a batch.",
                      "<b>Group</b> all images of a batch. If look-alike images connect two batches, those batches stay together as well.",
                      "<b>Allocate</b> whole batches to 70 / 15 / 15 with GroupShuffleSplit. It does not balance classes by itself, so 300 allocations are tried and the best balanced one is kept.",
                      "<b>Verify</b> that no batch is in more than one partition, and write batch_leakage_verification_report.csv with one line per batch.",
                      "<b>Augment afterwards</b>, and only the training images, so every new version stays with its parent image and its batch."]),
            Preformatted(SNIPPET, CODE),
            P("To use it: <font face='Courier'>python week02/batch_splitting.py --batch-file my_batches.csv</font>. The file needs the columns Image_ID and Manufacturing_Batch_ID. "
              "With few batches, exact percentages or every defect class in every partition may be impossible. A final test on a batch produced later is the strongest check.")]


def run():
    rd = lambda f: pd.read_csv(f, keep_default_na=False)
    inv, leak, cons = rd(WEEK01 / "batch_verification_report.csv"), rd(REVIEW / "leakage_verification_report.csv"), rd(WEEK01 / "annotation_consistency_report.csv")
    pairs, groups, split = rd(REVIEW / "similarity_analysis.csv"), rd(REVIEW / "similarity_group_report.csv"), rd(REVIEW / "similarity_split_report.csv")
    bands, th, cnt = rd(REVIEW / "similarity_phash_bands.csv"), rd(REVIEW / "similarity_thresholds.csv"), rd(REVIEW / "similarity_counts.csv")
    n, linked = len(rd(SPLITS / "all_partitions.csv")), pairs[pairs.Linked == "Yes"]
    old = leak[leak.Area == "Comparison"]; old = int(old.Problems_Found.iloc[0]) if len(old) else None
    passed, failed = int((leak.Status == "PASS").sum()), int((leak.Status == "FAIL").sum())
    far = int((linked.pHash_Distance > PHASH_CANDIDATE).sum()); near = pairs[pairs.pHash_Distance <= 30]
    refs = int(inv[inv.Source_Checked.str.startswith(("Folder", "Metadata", "Readme", "Batch_ID"))].Batch_References_Found.sum())
    if refs:
        log.warning("Batch information was found. Review the wording of the PDF reports: they are written for a dataset without batch IDs.")

    build("batch_id_limitation_report.pdf", "Manufacturing Batch ID Limitation", [
        P(f"<b>MVTec AD does not contain manufacturing batch IDs.</b> We looked in every place listed below and found {refs} references. "
          f"All {n:,} images are therefore marked \"Not Provided\", and no batch IDs were made up."),
        P("<b>Consequence:</b> a batch-disjoint split can be neither made nor verified. The current split is a similarity-group split and must not be called batch-disjoint."),
        P("1. What was checked", H), investigation(inv),
        P("2. Why batch independence cannot be established", H),
        P("Items from one batch share material, machine settings and wear. If a batch is in both training and test, a model can recognise the batch instead of the defect, and the test score looks too good. "
          "To rule this out we must know the batch of every image. Nothing in the pictures proves it: two items from one batch can look different, and two items from different batches can look the same."),
        P("3. Three things that must not be confused", H), table(["Term", "What it tells us", "Where it comes from", "In this project"], THREE, (4, 5.2, 4, 3.8)),
        P("4. What the limitation means for results", H),
        *bullets(["Report test scores as \"similarity-group split, batch independence unknown\".", "Do not claim that the model works on a new production batch. That has not been tested.",
                  "Scores may still be too optimistic, because images of one unknown batch can be in several partitions."]),
        P("5. How batch leakage will be prevented when batch IDs are available", H), *future()])

    H2 = lambda s, need=5: [CondPageBreak(need * cm), P(s, H)]
    prod = split[split.Level.isin(["All images", "Condition", "Product"])]
    e = [P("This report answers the review of Week 01 and Week 02. <b>The reviewer was right to ask.</b> "
           + (f"The earlier split separated {old} look-alike pairs across training, validation and test. The corrected split separates "
              f"{leak[leak.Check.str.startswith('Linked look-alike')].Problems_Found.iloc[0]}. " if old is not None else "")
           + "Batch independence still cannot be verified, because the dataset has no batch IDs."),
         *H2("1. Reviewer feedback"), P(f"<i>\"{FEEDBACK}\"</i>"),
         table(["Point raised", "Answer", "Section"], [("Document the missing batch IDs", "Investigated and documented; all images marked Not Provided", "2, 3"),
               ("Explain similarity-group splitting", "Implemented, tested and explained", "4 to 8"), ("Explain how batch leakage would be prevented", "Method explained, coded and tested", "10")], (6, 9, 2)),
         *H2("2. Batch ID investigation"), investigation(inv),
         *H2("3. Why batch independence cannot be shown"),
         P("The dataset publishers do not say which items were produced together. Without that, no split can be proved to keep batches apart. We did not invent batch IDs, because a check against invented IDs would prove nothing."),
         table(["Term", "What it tells us", "Where it comes from", "In this project"], THREE, (4, 5.2, 4, 3.8)),
         *H2("4. Why similarity groups were used"),
         P("One kind of leakage can be found without batch IDs: photos of the same item or surface. If one is in training and another in the test set, the model is tested on something it has already seen. "
           "Similarity groups prevent this. They are an alternative for a different and smaller problem, not a replacement for batch IDs."),
         *H2("5. How similarity was measured"),
         P(f"All {int(cnt.Pairs_Compared[0]):,} pairs of images of the same product were compared by <b>pHash</b>. It shrinks a picture, keeps its coarse light and dark pattern, and stores it as 256 bits. "
           "The distance is the number of different bits: 0 means the same look, about 128 means unrelated."),
         P(f"<b>pHash alone was not enough.</b> Of the pairs with a distance up to 30 that were examined in detail, only {int(near.Linked.eq('Yes').sum())} of {len(near):,} were linked. Different capsules in the same position look the same to pHash. "
           f"In the other direction, {far} of the {len(linked)} linked pairs have a distance above {PHASH_CANDIDATE}, because the camera or item had moved."),
         table(["pHash distance", "Pairs examined in detail", "Detail confirmed", "Percent"], [(r.pHash_Distance, f"{r.Pairs_Compared:,}", r.Detail_Confirmed, f"{r.Confirmed_Percent}%") for r in bands.itertuples()], (4.2, 4.6, 4.2, 4)),
         P(f"So {int(cnt.Pairs_In_Detail[0]):,} candidate pairs were lined up and their fine detail compared (<b>detail score</b>, 1 = same). For pills, whose shape and imprint are always equal, the coloured speckles were compared too. "
           "No neural-network embeddings were used."),
         *H2("6. Thresholds and how groups are made", 8),
         P("Two images are linked if any of these is true:"),
         *bullets(["They have exactly the same pixels.", f"Their pHash distance is {PHASH_NEAR_IDENTICAL} or less.", "Their detail score reaches the product's threshold.",
                   f"For pills, their speckle score reaches {SPECKLE_THRESHOLD['pill']}."]),
         P("Links are chained: if A matches B and B matches C, all three form one group with one ID, such as SIM_0001. Images without a match get their own ID."),
         table(["Product", "Threshold", "Pairs linked", "Highest score not linked by detail"], [(r.Product_Category, f"{r.Detail_Threshold:.2f}", r.Pairs_Linked, f"{float(r.Highest_Score_Below):.2f}") for r in th.itertuples()], (4.2, 3.6, 3.6, 5.6)),
         P("The thresholds were set by viewing pairs above and below each cut-off. For carpet, hazelnut, metal nut, screw, tile, toothbrush and zipper there is a visible gap, and no cable pair came close. Pill repeats are separated by their speckles. For <b>bottle, capsule, grid, leather, transistor and wood there is no clear gap</b>, "
           "so the choice is a judgement. There, some linked images show different items. That is the safer mistake: it only keeps two images in one partition."),
         picture("similarity_scores.png", folder=REVIEW), picture("similarity_threshold_validation.png", width=11.5, max_h=24.5, folder=REVIEW),
         *H2("7. Groups and partitions", 8),
         P(f"There are <b>{len(groups)} groups with 2 or more images</b>, holding {int(groups.Images.sum())} images. The largest has {int(groups.Images.max())}. "
           "Whole groups were placed first, largest first, where their classes were most needed. Single images then filled every product and defect class up to its target."),
         table(["Images", "Total", "Training", "Validation", "Test", "Groups of 2+"], [(r.Name, f"{r.Images:,}", f"{r.Train:,} ({float(r.Train_Percent):.1f}%)", f"{r.Validation} ({float(r.Validation_Percent):.1f}%)", f"{r.Test} ({float(r.Test_Percent):.1f}%)", r.Similar_Groups)
                for r in prod.itertuples()], (3.4, 2, 3.4, 3.2, 3, 2)),
         P("The shares are not exactly 70 / 15 / 15 because each of the 88 product and class combinations is rounded to whole images, with at least one in each partition, and groups are never divided."),
         *H2("8. Leakage verification", 8),
         P(f"A separate program read the saved files again: <b>{passed} checks passed, {failed} failed</b>, and the batch check is not verifiable."),
         table(["Check", "Problems", "Status", "Note"], [(r.Check, r.Problems_Found, r.Status, r.Note) for r in leak.itertuples()], (7.4, 2, 2.9, 4.7)),
         *H2("9. Limits of similarity-group splitting"),
         *bullets(["<b>It does not give batch independence.</b> Different items from one batch look different, so they are not grouped.",
                   "<b>Turned items can be missed.</b> The comparison allows shifts and small turns only. The same screw, hazelnut, bottle or nut photographed at another angle may not be found.",
                   "<b>The other side of an item</b> cannot be matched.", "<b>Not every pair was compared in detail:</b> up to about 800 per product, chosen by pHash and by a fast shift search.",
                   "<b>The thresholds depend on this dataset</b> and must be checked again for other images."]),
         *H2("10. Future batch-disjoint splitting", 9), *future(),
         *H2("11. What was changed", 8),
         table(["File", "Change"], [("week02/similarity_analysis.py", "New: pHash, detail score, thresholds and groups"), ("week02/dataset_splitting.py", "Now uses similarity groups, and switches to batch IDs if they exist"),
               ("week02/batch_splitting.py", "New: batch-disjoint splitting for real batch IDs"), ("week02/leakage_verification.py", "New: independent leakage check"),
               ("week02/update_deliverables.py", "New: batch investigation, updated Week 01 files"), ("week02/review_reports.py", "New: this report and the batch limitation report"),
               ("Augmentation", "Made again from the new training set; every image carries its parent's group ID"), ("Week 01 manifest", "Six new columns; no existing column was changed"),
               ("Resizing and lighting", "Method and settings unchanged")], (6, 11)),
         *H2("12. Final verification", 8)]
    ver = rd(OUT / "augmentation_verification.csv")
    al = ver[ver.Mask_Aligned.astype(str) != "Not applicable"]
    e += [table(["Item", "Result"], [("Images in the dataset and in the partitions", f"{n:,}"), ("Similarity groups in more than one partition", leak[leak.Check.str.startswith("Similarity groups in")].Problems_Found.iloc[0]),
                ("Exact duplicates across partitions", leak[leak.Check.str.startswith("Exact")].Problems_Found.iloc[0]), ("Augmented images that passed every check", f"{(ver.Status == 'PASS').sum():,} of {len(ver):,}"),
                ("Augmented masks still lined up", f"{(al.Mask_Aligned.astype(str) == 'True').sum():,} of {len(al):,}"), ("Annotation checks", f"{(cons.Status == 'PASS').sum()} passed, {(cons.Status == 'FAIL').sum()} failed"),
                ("Batch-disjoint", "Not verifiable: no batch IDs in the dataset")], (9.5, 7.5)),
          P("Dataset: MVTec AD, Bergmann et al., CVPR 2019 and IJCV 2021, CC BY-NC-SA 4.0. The pictures in this report are adapted from it and share that license.", ParagraphStyle("f", parent=B, fontSize=8, leading=11))]
    build("week01_week02_review_corrections.pdf", "Week 01 and Week 02 Review Corrections", e)


if __name__ == "__main__":
    run()
