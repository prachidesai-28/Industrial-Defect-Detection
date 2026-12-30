"""Settings and small helpers shared by every Week 02 module."""
import logging, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")       # no version check over the internet
import cv2
import numpy as np
import pandas as pd

# ---------- Folders ----------
PROJECT = Path(__file__).resolve().parent.parent             # the Week 01 project folder
WEEK01 = PROJECT / "week01_output"
RAW = WEEK01 / "organized_dataset"                           # originals: only ever read
DATA = PROJECT / "data"
RESIZED, LIGHTING = DATA / "processed" / "resized", DATA / "processed" / "lighting_corrected"
AUGMENTED, MASKS = DATA / "processed" / "augmented", DATA / "processed" / "masks"
SPLITS = DATA / "splits"
OUT = PROJECT / "week02_output"
REVIEW = PROJECT / "review_output"                           # similarity and leakage reports

# ---------- Settings you may change ----------
SEED = 42
IMAGE_SIZE = 512                 # chosen from the resize comparison (see the report)
SIZES = (224, 256, 512)          # sizes that are compared
INTERPOLATION = "area"           # chosen from the interpolation comparison
LIGHTING_METHOD = "gamma"        # chosen from the lighting comparison (see the report)
AUG_PER_DEFECT = 2               # new versions of each defective training image
AUG_PER_NORMAL = 1               # new versions of each selected normal training image
WORKERS = min(8, os.cpu_count() or 2)

INTERP = {"bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC, "area": cv2.INTER_AREA}

OUT.mkdir(parents=True, exist_ok=True)
REVIEW.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler(OUT / "week02.log", encoding="utf-8")])
log = logging.getLogger("week02")


def read_image(path):
    """Read an image as 3-channel BGR. Works with any Windows folder name."""
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


def read_mask(path):
    """Read a mask as 0/255."""
    m = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"Cannot read mask: {path}")
    return np.where(m > 0, 255, 0).astype(np.uint8)


def save_png(path, img):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    buf.tofile(str(path))


def load_manifest():
    """Load the Week 01 manifest and confirm that the files it lists exist."""
    f = WEEK01 / "image_manifest_extended.csv"
    if not f.is_file():
        sys.exit(f"\nWeek 01 output not found: {f}\nRun Week 01 first:  python week01_pipeline.py\n")
    m = pd.read_csv(f, keep_default_na=False)
    missing = [p for p in list(m.Image_Path) + [p for p in m.Mask_Path if p] if not (RAW / p).is_file()]
    if missing:
        sys.exit(f"\n{len(missing)} dataset files are missing, for example:\n  {RAW / missing[0]}\n"
                 "Run Week 01 again:  python week01_pipeline.py\n")
    m["Class_Key"] = m.Product_Category + "/" + m.Defect_Class
    return m


def parallel(fn, items, what=""):
    """Run fn on every item using several threads, logging progress."""
    items, out = list(items), []
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, r in enumerate(ex.map(fn, items), 1):
            out.append(r)
            if what and i % 1000 == 0:
                log.info("  %s: %d / %d", what, i, len(items))
    return out


def surrounding_ring(mask, width=None):
    """The normal area just around a defect, used as its local background."""
    width = width or max(3, mask.shape[0] // 40)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1,) * 2)
    return (cv2.dilate(mask, k) > 0) & (mask == 0)


def defect_signal(img, mask):
    """How strongly a defect stands out: colour difference from its surroundings plus the
    texture inside it, in Lab colour units. Larger is more visible."""
    inside, ring = mask > 0, surrounding_ring(mask)
    if inside.sum() < 1 or ring.sum() < 1:
        return 0.0
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[inside], lab[ring]
    return float(np.sqrt(((a.mean(0) - b.mean(0)) ** 2).sum() + a.var(0).sum()))


def contrast_to_noise(img, mask):
    """Colour difference between defect and surroundings, divided by the surrounding noise."""
    inside, ring = mask > 0, surrounding_ring(mask)
    if inside.sum() < 1 or ring.sum() < 1:
        return 0.0
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[inside], lab[ring]
    return float(np.sqrt(((a.mean(0) - b.mean(0)) ** 2).sum()) / (np.sqrt(b.var(0).sum()) + 1.0))


def ssim(a, b):
    """Structural similarity of two images (1.0 = identical), on brightness."""
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32); b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    c1, c2, ma, mb = 6.5025, 58.5225, g(a), g(b)
    va, vb, cov = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    return float((((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))).mean())
