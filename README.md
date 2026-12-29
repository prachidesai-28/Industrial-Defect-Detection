# Industrial Defect Detection

Industrial quality inspection and multi-class defect detection, prepared for Vision Transformers.
The project turns a public Kaggle dataset into checked, normalized and split training data.

| Week | Content | Status |
|---|---|---|
| 01 | Dataset selection, organization, image manifest and annotation audit | Done |
| 02 | Size and lighting normalization, defect-preserving augmentation, data split | Done |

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
- There are no exact duplicates. 29 look-alike pairs are listed for review.
- The dataset has no manufacturing batch information, so `Batch_ID` is `Not Provided` for every image.

Report: [week01_report.docx](week01_output/week01_report.docx) | Manifest: [CSV](week01_output/image_manifest.csv), [Excel](week01_output/image_manifest.xlsx)

## Week 02 results

| Step | Choice | Reason |
|---|---|---|
| Image size | 512 x 512 | At 224 x 224, 224 of 1,258 defects are under 16 pixels wide; at 512 x 512 only 19 are |
| Interpolation | Area for images, nearest-neighbour for masks | Best defect detail at 224 and 256, and no edge halos |
| Lighting | Gamma | Weakens 4% of defects (CLAHE 19%, histogram equalization 31%) |
| Augmentation | 2,586 new training images | 2,585 passed every check and are used |
| Split | 3,730 train / 812 validation / 812 test | Every product and defect class is in all three |

![Lighting correction comparison](week02_output/lighting_correction_comparison.png)

![Augmentation samples](week02_output/augmentation_samples.png)

![Dataset split](week02_output/dataset_split_distribution.png)

Report: [week02_final_report.pdf](week02_output/week02_final_report.pdf)

## Limitations

- **The split is not batch-disjoint.** The dataset has no batch IDs, so this can be neither done nor tested. Look-alike images are kept in one partition instead.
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
|-- data/splits/                  Train, validation and test lists
|-- docs/                         Dataset, setup and GitHub guides
|-- requirements.txt
```

Created when the scripts run, and not uploaded: `week01_output/organized_dataset/`, `data/raw/` and `data/processed/`.

## Credits

Dataset: Paul Bergmann, Michael Fauser, David Sattlegger and Carsten Steger (MVTec Software GmbH).
Cite the papers in [docs/DATASET.md](docs/DATASET.md) if you use it. The code was developed with help from Claude (Anthropic).
