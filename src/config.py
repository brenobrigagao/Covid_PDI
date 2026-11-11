from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

COVID_DIR = RAW / "covid-chestxray-dataset"
KAGGLE_DIR = RAW / "chest_xray"

SEED = 42
SEEDS = list(range(10))         
N_COVID, N_BACT, N_VIRAL, N_NORMAL = 130, 145, 145, 138
TEST_SIZE = 0.30
N_FOLDS = 5
IMG_SIZE = 512
GLCM_LEVELS = 32
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
MIN_LUNG_AREA = 0.01            
MIN_REGION = 0.001

VARIANTS = ["original", "clahe", "lung", "border"]

TEXTURE = ["contrast", "correlation", "energy", "homogeneity", "glcm_mean",
           "glcm_variance", "entropy", "idm", "std", "smoothness", "rms",
           "skewness", "kurtosis"]
MORPH = ["area", "perimeter", "compactness", "thin_ratio",
         "eccentricity", "solidity", "extent"]
LBP = [f"lbp_{i}" for i in range(10)]
FEATURE_GROUPS = {"texture": TEXTURE, "morph": MORPH, "lbp": LBP}