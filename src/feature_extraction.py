
import cv2
import numpy as np
import pandas as pd

from tqdm import tqdm

from src.config import PROC, IMG_SIZE
from src.features_core import (
    texture_features,
    morph_from_image,
)

def load_image(path):
    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError(
            f"Não foi possível carregar a imagem: {path}"
        )

    return cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

def extract_features(path):
    image = load_image(path)

    mask = np.ones(
        image.shape,
        dtype=bool
    )

    texture = texture_features(
        image,
        mask
    )

    morphology = morph_from_image(image)

    return {
        **texture,
        **morphology,
    }

def build_feature_dataset():
    dataset = pd.read_csv(
        PROC / "selected_images.csv"
    )

    extracted = []

    for path in tqdm(
        dataset["path"],
        desc="Extracting features"
    ):
        extracted.append(
            extract_features(path)
        )

    features_df = pd.DataFrame(extracted)

    result = pd.concat(
        [
            dataset[["path", "label"]].reset_index(drop=True),
            features_df.reset_index(drop=True),
        ],
        axis=1,
    )

    output_path = PROC / "features_original.csv"
    result.to_csv(
        output_path,
        index=False
    )
    print(f"Dataset salvo em: {output_path}")
    print(f"Shape: {result.shape}")
    return result

if __name__ == "__main__":
    build_feature_dataset()
