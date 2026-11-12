import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import skew, kurtosis
from skimage.feature import graycomatrix, local_binary_pattern
from skimage.measure import label, regionprops
from skimage.segmentation import clear_border
from config import *


def load(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def apply_clahe(img):
    return cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID).apply(img)


def _ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def segment_lungs(img):
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = clear_border(blur < t)
    bw = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(7))
    lab = label(bw)
    props = [r for r in regionprops(lab) if r.area > MIN_LUNG_AREA * IMG_SIZE ** 2]
    props = sorted(props, key=lambda r: -r.area)[:2]
    if props:
        mask = np.isin(lab, [r.label for r in props])
        mask = ndi.binary_fill_holes(mask)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(15)) > 0
        if 0.05 < mask.mean() < 0.60:
            return mask, True
    fb = np.zeros(img.shape, np.uint8)
    c = IMG_SIZE // 2
    cv2.ellipse(fb, (c, c), (int(IMG_SIZE * 0.33), int(IMG_SIZE * 0.40)), 0, 0, 360, 1, -1)
    return fb > 0, False


def texture_features(img, mask):
    ys, xs = np.where(mask)
    if len(ys) < 100:
        return {k: 0.0 for k in TEXTURE}
    roi = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    L = GLCM_LEVELS
    q = np.minimum((roi.astype(np.float32) / 256 * L).astype(np.uint8) + 1, L)
    q[~m] = 0                                
    g = graycomatrix(q, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=L + 1, symmetric=True, normed=False)[1:, 1:, 0, :]
    P = np.zeros((L, L))
    for a in range(g.shape[2]):
        s = g[:, :, a].sum()
        if s > 0:
            P += g[:, :, a] / s
    if P.sum() == 0:
        return {k: 0.0 for k in TEXTURE}
    P /= P.sum()
    i, j = np.indices(P.shape)
    mu = (i * P).sum()
    var = (((i - mu) ** 2) * P).sum()
    nz = P[P > 0]
    x = roi[m].astype(np.float64)
    return {
        "contrast": (P * (i - j) ** 2).sum(),
        "correlation": ((i - mu) * (j - mu) * P).sum() / var if var > 0 else 0.0,
        "energy": (P ** 2).sum(),
        "homogeneity": (P / (1 + np.abs(i - j))).sum(),
        "glcm_mean": mu,
        "glcm_variance": var,
        "entropy": -(nz * np.log2(nz)).sum(),
        "idm": (P / (1 + (i - j) ** 2)).sum(),
        "std": x.std(),
        "smoothness": 1 - 1 / (1 + (x.std() / 255) ** 2),
        "rms": np.sqrt((x ** 2).mean()),
        "skewness": skew(x),
        "kurtosis": kurtosis(x),
    }


def lbp_features(img, mask):
    ys, xs = np.where(mask)
    if len(ys) < 100:
        return {k: 0.0 for k in LBP}
    roi = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    lbp = local_binary_pattern(roi, 8, 1, "uniform")
    h = np.bincount(lbp[m].astype(int), minlength=10)[:10].astype(float)
    h /= max(h.sum(), 1)
    return {f"lbp_{k}": v for k, v in enumerate(h)}


def morph_from_mask(bw):
    lab = label(bw > 0)
    props = [r for r in regionprops(lab) if r.area > MIN_REGION * IMG_SIZE ** 2]
    if not props:
        return {k: 0.0 for k in MORPH}
    area = sum(r.area for r in props)
    perim = sum(r.perimeter for r in props)
    big = max(props, key=lambda r: r.area)
    return {
        "area": area, "perimeter": perim,
        "compactness": perim ** 2 / (4 * np.pi * area),
        "thin_ratio": 4 * np.pi * area / (perim ** 2 + 1e-9),
        "eccentricity": big.eccentricity, "solidity": big.solidity, "extent": big.extent,
    }


def morph_from_image(img):
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, _ellipse(7))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, _ellipse(7))
    return morph_from_mask(bw)


def extract(path, variant):
    img = load(path)
    full = np.ones(img.shape, bool)
    ok = True
    if variant == "original":
        mask, morph = full, morph_from_image(img)
    elif variant == "clahe":
        img = apply_clahe(img)
        mask, morph = full, morph_from_image(img)
    else:
        lungs, ok = segment_lungs(apply_clahe(img))
        if variant == "lung":
            img = apply_clahe(img)
            mask, morph = lungs, morph_from_mask(lungs)
        elif variant == "border":               
            dil = cv2.dilate(lungs.astype(np.uint8), _ellipse(31)) > 0
            mask, morph = ~dil, {}
        else:
            raise ValueError(variant)
    return {**texture_features(img, mask), **lbp_features(img, mask), **morph, "seg_ok": ok}