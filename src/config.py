
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

COVID_DIR = RAW / "covid-chestxray-dataset"
KAGGLE_DIR = RAW / "chest_xray"

SEED = 42
SEEDS = list(range(10))

N_COVID = 130
N_BACT = 145
N_VIRAL = 145
N_NORMAL = 138

TEST_SIZE = 0.30
N_FOLDS = 5
IMG_SIZE = 512
GLCM_LEVELS = 32
MIN_REGION = 0.001

CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
MIN_LUNG_AREA = 0.01

TEXTURE = [
    "contrast",
    "correlation",
    "energy",
    "homogeneity",
    "glcm_mean",
    "glcm_variance",
    "entropy",
    "idm",
    "std",
    "smoothness",
    "rms",
    "skewness",
    "kurtosis",
]

MORPH = [
    "area",
    "perimeter",
    "max_radius",
    "min_radius",
    "eccentricity",
    "equidiameter",
    "elongatedness",
    "morph_entropy",
    "circularity_i",
    "circularity_ii",
    "compactness",
    "dispersion",
    "sd_image",
    "shape_index",
    "thin_ratio",
    "solidity",
    "extent",
]

FEATURE_GROUPS = {
    "texture": TEXTURE,
    "morph": MORPH,
}

PROC.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
