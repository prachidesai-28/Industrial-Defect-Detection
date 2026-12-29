# Dataset: selection, source and license

## Source

| Item | Detail |
|---|---|
| Name | MVTec AD (MVTec Anomaly Detection) |
| Kaggle page | <https://www.kaggle.com/datasets/ipythonx/mvtec-ad>, version 2 |
| Kaggle uploader | Innat (`ipythonx`) |
| Original authors | Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger (MVTec Software GmbH) |
| Original page | <https://www.mvtec.com/company/research/datasets/mvtec-ad> |
| License | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |

## Why this dataset

It has real photographs, normal and defective images, named defect types and pixel-level masks for 15 products.

| Dataset on Kaggle | Decision |
|---|---|
| MVTec AD (`ipythonx/mvtec-ad`) | Selected |
| VisA (`tensura3607/amazon-visa-anomaly`) | Runner-up; its CC BY 4.0 license allows commercial use |
| KolektorSDD (`echloeprice/kolektor-surface-defect-dataset`) | One product and 399 images |
| NEU Surface Defect (`kaustubhdikshit/neu-surface-defect-database`) | No normal images or masks |
| DAGM 2007 (`mhskjelvareid/dagm-2007-competition-dataset-optical-inspection`) | Images are synthetic |
| Strip Steel (`colabsss/strip-steel-surface-defect-dataset`) | Its batch IDs are row numbers with no link to the images |

## Download

`python week01_pipeline.py` downloads version 2 with `kagglehub`. A Kaggle login was not needed when this was tested.

To download it by hand, open the Kaggle page, choose **Download**, extract the file and run:

```
python week01_pipeline.py --source path/to/extracted/folder
```

If Kaggle asks you to sign in, never put `kaggle.json` or a token in this folder.

## License rules followed here

- **Non-commercial:** do not use the dataset or models trained on it commercially without asking MVTec.
- **Attribution:** the authors are credited here, in the README and in the reports.
- **Changes:** the sample figures show resized, lighting-corrected, augmented or outlined versions of MVTec AD images.
- **ShareAlike:** the figures that contain dataset images, including those inside the reports, are shared under CC BY-NC-SA 4.0.
- **Redistribution:** the full dataset is not uploaded. Only small sample figures are included.

This is a plain summary, not legal advice.

## Citation

1. Bergmann P, Fauser M, Sattlegger D, Steger C. MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. CVPR 2019, 9584-9592.
2. Bergmann P, Batzner K, Fauser M, Sattlegger D, Steger C. The MVTec Anomaly Detection Dataset. International Journal of Computer Vision 2021;129:1038-1059. doi:10.1007/s11263-020-01400-4
