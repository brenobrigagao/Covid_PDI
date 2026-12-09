import cv2
import numpy as np

from scipy.stats import skew, kurtosis
from skimage.feature import graycomatrix
from skimage.measure import label, regionprops

from src.config import (
    IMG_SIZE,
    GLCM_LEVELS,
    MIN_REGION,
    TEXTURE,
    MORPH,
)

def texture_features(img, mask):
    ys, xs = np.where(mask)

    if len(ys) < 100:
        return {k: 0.0 for k in TEXTURE}

    roi = img[
        ys.min():ys.max() + 1,
        xs.min():xs.max() + 1
    ]

    m = mask[
        ys.min():ys.max() + 1,
        xs.min():xs.max() + 1
    ]

    L = GLCM_LEVELS

    q = np.minimum(
        (roi.astype(np.float32) / 256 * L).astype(np.uint8) + 1,
        L
    )

    q[~m] = 0

    g = graycomatrix(
        q,
        [1],
        [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=L + 1,
        symmetric=True,
        normed=False
    )[1:, 1:, 0, :]

    P = np.zeros((L, L), dtype=np.float64)

    for a in range(g.shape[2]):
        s = g[:, :, a].sum()

        if s > 0:
            P += g[:, :, a] / s

    if P.sum() == 0:
        return {k: 0.0 for k in TEXTURE}

    P /= P.sum()

    i, j = np.indices(P.shape)

    mu_i = (i * P).sum()
    mu_j = (j * P).sum()

    var_i = (((i - mu_i) ** 2) * P).sum()
    var_j = (((j - mu_j) ** 2) * P).sum()

    nz = P[P > 0]

    x = roi[m].astype(np.float64)

    pixel_std = x.std()

    sk = skew(x) if len(x) > 2 else 0.0
    ku = kurtosis(x) if len(x) > 3 else 0.0

    if not np.isfinite(sk):
        sk = 0.0

    if not np.isfinite(ku):
        ku = 0.0

    denominator = np.sqrt(var_i * var_j)

    correlation = (
        ((i - mu_i) * (j - mu_j) * P).sum()
        / denominator
        if denominator > 0
        else 0.0
    )

    return {
        "contrast": (P * (i - j) ** 2).sum(),

        # calculada, mas fora da lista TEXTURE da config (nao entra nos modelos)
        "dissimilarity": (P * np.abs(i - j)).sum(),

        "correlation": correlation,

        "energy": (P ** 2).sum(),

        "homogeneity": (
            P / (1 + np.abs(i - j))
        ).sum(),

        "glcm_mean": mu_i,

        "glcm_variance": var_i,

        "entropy": -(nz * np.log2(nz)).sum(),

        "idm": (
            P / (1 + (i - j) ** 2)
        ).sum(),

        "std": pixel_std,

        "smoothness": (
            1 - 1 / (1 + (pixel_std / 255) ** 2)
        ),

        "rms": np.sqrt((x ** 2).mean()),

        "skewness": sk,

        "kurtosis": ku,
    }


# ============================================================
# MORPHOLOGICAL FEATURES (14, conforme a Fig. 1 do artigo)
# ============================================================

def morph_from_mask(bw, intensity_img=None):
    # intensity_img mantido na assinatura por compatibilidade; nao e mais
    # usado (sd_image foi removido para alinhar ao conjunto de 27 atributos).
    lab = label(bw > 0)

    props = [
        r for r in regionprops(lab)
        if r.area > MIN_REGION * IMG_SIZE ** 2
    ]

    if not props:
        return {k: 0.0 for k in MORPH}

    area = sum(r.area for r in props)
    perimeter = sum(r.perimeter for r in props)

    big = max(props, key=lambda r: r.area)

    area_big = big.area
    perimeter_big = big.perimeter

    cy, cx = big.centroid
    coords = big.coords

    distances = np.sqrt(
        (coords[:, 0] - cy) ** 2
        + (coords[:, 1] - cx) ** 2
    )

    max_radius = distances.max() if len(distances) else 0.0
    min_radius = distances.min() if len(distances) else 0.0

    major_axis = big.major_axis_length
    minor_axis = big.minor_axis_length

    elongatedness = (
        major_axis / minor_axis
        if minor_axis > 0
        else 0.0
    )

    equidiameter = np.sqrt(4 * area_big / np.pi)

    circularity_i = (
        4 * np.pi * area_big / perimeter_big ** 2
        if perimeter_big > 0
        else 0.0
    )

    circularity_ii = (
        4 * area_big / (np.pi * major_axis ** 2)
        if major_axis > 0
        else 0.0
    )

    compactness = (
        perimeter ** 2 / (4 * np.pi * area)
        if area > 0
        else 0.0
    )

    mean_radius = distances.mean() if len(distances) else 0.0

    dispersion = (
        distances.std() / mean_radius
        if mean_radius > 0
        else 0.0
    )

    minr, minc, maxr, maxc = big.bbox

    component_mask = (
        lab[minr:maxr, minc:maxc] == big.label
    )

    p = component_mask.mean()

    if 0 < p < 1:
        morph_entropy = -(
            p * np.log2(p)
            + (1 - p) * np.log2(1 - p)
        )
    else:
        morph_entropy = 0.0

    shape_index = (
        perimeter_big / (4 * np.sqrt(area_big))
        if area_big > 0
        else 0.0
    )

    return {
        "area": area,
        "perimeter": perimeter,

        "max_radius": max_radius,
        "min_radius": min_radius,

        "eccentricity": big.eccentricity,

        "equidiameter": equidiameter,

        "elongatedness": elongatedness,

        "morph_entropy": morph_entropy,

        "circularity_i": circularity_i,
        "circularity_ii": circularity_ii,

        "compactness": compactness,

        "dispersion": dispersion,

        "shape_index": shape_index,

        "thin_ratio": circularity_i,
    }


def _ellipse(k):
    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (k, k)
    )


def morph_from_image(img):
    _, bw = cv2.threshold(
        img,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    bw = cv2.morphologyEx(
        bw,
        cv2.MORPH_OPEN,
        _ellipse(7)
    )

    bw = cv2.morphologyEx(
        bw,
        cv2.MORPH_CLOSE,
        _ellipse(7)
    )

    return morph_from_mask(
        bw,
        intensity_img=img
    )