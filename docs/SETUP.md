# Setup and running in VS Code

## 1. Install

- [Python](https://www.python.org/downloads/) 3.10 or later. On Windows, tick **Add Python to PATH**.
- [VS Code](https://code.visualstudio.com/) with the **Python** extension.
- About 17 GB of free disk space.

## 2. Open the project

Choose **File > Open Folder** and select `Industrial-Defect-Detection`. Then choose **Terminal > New Terminal**.
On Windows, click the arrow beside **+** and pick **Command Prompt**.

## 3. Create the environment

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`(.venv)` appears at the start of the line. On Mac or Linux, use `source .venv/bin/activate`.

## 4. Run

| Command | What it does | Expected ending |
|---|---|---|
| `python week01_pipeline.py` | Downloads 5.3 GB, organizes and audits it | `[week01] Done` |
| `python verify_local.py` | Checks Week 01 | `ALL CHECKS PASSED` |
| `python week02/main.py` | Runs all of Week 02 | `WEEK 02 COMPLETE` |
| `python verify_week02.py` | Checks Week 02 | `ALL WEEK 02 CHECKS PASSED` |

`main.py` also runs the similarity, leakage and review steps. After it has run once, each Week 02 part can be run alone, for example `python week02/lighting_correction.py`.

## 5. Troubleshooting

| Message | Fix |
|---|---|
| `python is not recognized` | Reinstall Python with **Add Python to PATH** ticked |
| `No such file or directory` | The terminal is in the wrong folder; run `dir` and look for `week01_pipeline.py` |
| `No module named ...` | Activate `.venv`, then `pip install -r requirements.txt` |
| `429 Too Many Requests` | Kaggle is limiting requests; wait a few minutes and try again |
| `Week 01 output not found`, `dataset files are missing` or `organized_dataset is missing` | Run `python week01_pipeline.py` |
| `Not enough disk space` | Set `IMAGE_SIZE = 256` in `week02/common.py` |
