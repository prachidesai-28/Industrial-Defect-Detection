# Industrial Defect Detection

Industrial quality inspection and multi-class defect detection, prepared for Vision Transformers.
The project turns a public Kaggle dataset into checked, normalized and split training data.

| Week | Content | Status |
|---|---|---|
| 01 | Dataset selection, organization, image manifest and annotation audit | Done |
| 02 | Size and lighting normalization, defect-preserving augmentation, data split | Done |
| Review | Similarity-group splitting, leakage checks, batch ID limitation | Done |

![Defect masks on original images](week01_output/verification_preview.png)

*One defect per product, with its segmentation mask in red. Images: MVTec AD, CC BY-NC-SA 4.0.*

## Dataset

**MVTec AD** from Kaggle: <https://www.kaggle.com/datasets/ipythonx/mvtec-ad> (5.3 GB).

| Images | Normal | Defective | Products | Defect classes | Masks | Batch IDs |
|---|---|---|---|---|---|---|
| 5,354 | 4,096 | 1,258 | 15 | 73 | 1,258 | None |

**The dataset is not in this repository.** The Week 01 script downloads it from Kaggle.
It is licensed for non-commercial use only. See [docs/DATASET.md](docs/DATASET.md) for the selection, source and license.

## Quick start

You need Python 3.10 or later and about 17 GB of free disk space. For details and troubleshooting, see [docs/SETUP.md](docs/SETUP.md).

```
git clone https://github.com/prachidesai-28/Industrial-Defect-Detection.git
cd Industrial-Defect-Detection
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python week01_pipeline.py
python verify_local.py
python week02/main.py
python verify_week02.py
```

On Mac or Linux, activate with `source .venv/bin/activate`.
The two `verify` scripts should end with `ALL CHECKS PASSED` and `ALL WEEK 02 CHECKS PASSED`.

## Week 01 results

- All 1,258 defective images have a mask of the right size with values 0 and 255 only.
- There are no exact duplicates. The first check listed 29 look-alike pairs; the review analysis replaced it.
- The dataset has no manufacturing batch information, so `Batch_ID` is `Not Provided` for every image.

Report: [week01_report.docx](week01_output/week01_report.docx) | Manifest: [CSV](week01_output/image_manifest.csv), [Excel](week01_output/image_manifest.xlsx)

## Week 02 results

| Step | Choice | Reason |
|---|---|---|
| Image size | 512 x 512 | At 224 x 224, 224 of 1,258 defects are under 16 pixels wide; at 512 x 512 only 19 are |
| Interpolation | Area for images, nearest-neighbour for masks | Best defect detail at 224 and 256, and no edge halos |
| Lighting | Gamma | Weakens 4% of defects (CLAHE 19%, histogram equalization 31%) |
| Augmentation | 2,583 new training images | All passed every check |
| Split | 3,729 train / 813 validation / 812 test | By similarity group; every product and defect class is in all three |

![Lighting correction comparison](week02_output/lighting_correction_comparison.png)

![Augmentation samples](week02_output/augmentation_samples.png)

![Dataset split](week02_output/dataset_split_distribution.png)

Report: [week02_final_report.pdf](week02_output/week02_final_report.pdf)

## Dataset Grouping and Batch Leakage Prevention

> **This split is not batch-disjoint.** MVTec AD contains no manufacturing batch IDs, so batch independence cannot be verified.
> Similarity-group splitting is used as an alternative.

| Term | Meaning | Source | Here |
|---|---|---|---|
| Manufacturing batch ID | Which production run made the item | The factory | `Not Provided` |
| Similarity group (`SIM_...`) | Which images look alike | Calculated from the images | Every image has one |
| Partition | Training, validation or test | Chosen for this project | Every image has one |

**Why batch IDs are unavailable.** File names, metadata inside the images, readme files and folders were all searched. None mentions a batch.
No IDs were made up, because a check against invented IDs would prove nothing.

**Why similarity groups.** Photos of the same item in both training and test data make scores look too good. That kind of leakage can be found without batch IDs.
The split used before the review separated 222 look-alike pairs across partitions. The current split separates none.

**How perceptual hashing works.** pHash shrinks an image, keeps its coarse light and dark pattern, and stores it as 256 bits.
The number of different bits is the distance: 0 is the same look, about 128 is unrelated.

**How groups are made.** Images are linked if their pHash distance is 12 or less, or if their fine detail matches after lining them up.
The second test is needed because pHash misses shifted photos and confuses different items in the same position. Pills are also compared by their coloured speckles.
Linked images form one group. There are 281 groups with 2 or more images, holding 720 images.

![Examples on each side of the threshold](review_output/similarity_threshold_validation.png)

**How the split uses them.** A whole group goes to one partition. The result is 3,729 training, 813 validation and 812 test images (69.65 / 15.18 / 15.17%).
Augmented images are made from training images only and keep their parent's group ID.

**What this does not guarantee.** Two different items from the same batch look different, so they are not grouped and may be in different partitions.
An item photographed after a large turn can also be missed. For bottle, capsule, grid, leather, transistor and wood there is no clear gap at the threshold, so the cut-off is a judgement.

**When batch IDs become available.** [`week02/batch_splitting.py`](week02/batch_splitting.py) gives every batch to one partition with `GroupShuffleSplit`,
keeps the best class balance of 300 allocations, and reports any batch found in more than one partition. It refuses similarity groups as batch IDs.

```
python week02/batch_splitting.py --demo                          # try it with made-up TEST batches, saves nothing
python week02/batch_splitting.py --batch-file my_batches.csv     # columns: Image_ID, Manufacturing_Batch_ID
```

Reports: [review corrections](review_output/week01_week02_review_corrections.pdf) | [batch ID limitation](review_output/batch_id_limitation_report.pdf) | [leakage checks](review_output/leakage_verification_report.csv)

## Limitations

- **The split is not batch-disjoint.** See [Dataset Grouping and Batch Leakage Prevention](#dataset-grouping-and-batch-leakage-prevention).
- **It is not the official MVTec AD split.** Results cannot be compared with published benchmark scores.
- **Some classes are small.** The smallest defect class has 8 images, with 1 in the test set.

## Project structure

```
Industrial-Defect-Detection/
|-- week01_pipeline.py            Week 01: download, organize, audit, report
|-- week01_kaggle_notebook.ipynb  Week 01 for Kaggle
|-- verify_local.py               Checks Week 01
|-- week02/                       Week 02 modules (start with main.py)
|-- verify_week02.py              Checks Week 02
|-- check_before_push.py          Looks for secrets and large files before a push
|-- week01_output/                Week 01 manifest, audits and report
|-- week02_output/                Week 02 charts, checks and report
|-- review_output/                Similarity groups, leakage checks and review reports
|-- data/splits/                  Train, validation and test lists
|-- docs/                         Dataset, setup and GitHub guides
|-- requirements.txt
```

Created when the scripts run, and not uploaded: `week01_output/organized_dataset/`, `data/raw/` and `data/processed/`.

## Credits

Dataset: Paul Bergmann, Michael Fauser, David Sattlegger and Carsten Steger (MVTec Software GmbH).
Cite the papers in [docs/DATASET.md](docs/DATASET.md) if you use it. The code was developed with help from Claude (Anthropic).
