
import hashlib
from pathlib import Path

import pandas as pd

from src.config import (
    COVID_DIR,
    KAGGLE_DIR,
    PROC,
    SEED,
    N_COVID,
    N_BACT,
    N_VIRAL,
    N_NORMAL,
)

PROC.mkdir(parents=True, exist_ok=True)

def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def select_covid():
    metadata = pd.read_csv(COVID_DIR / "metadata.csv")
    df = metadata[
        metadata["finding"].astype(str).str.contains(
            "COVID-19",
            case=False,
            na=False,
        )
        & (metadata["view"] == "AP")
        & (metadata["modality"] == "X-ray")
    ].copy()
    df["path"] = df["filename"].apply(
        lambda filename: str(
            COVID_DIR / "images" / filename
        )
    )
    df = df[
        df["path"].apply(lambda p: Path(p).exists())
    ]
    df["hash"] = df["path"].apply(md5)
    df = df.drop_duplicates("hash")

    print(
        "COVID AP disponíveis (sem duplicatas):",
        len(df),
    )
    if len(df) > N_COVID:
        df = df.sample(
            N_COVID,
            random_state=SEED,
        )
    return pd.DataFrame({
        "path": df["path"],
        "label": "covid",
    })

def select_kaggle():
    rows = []

    for path in KAGGLE_DIR.rglob("*.jp*g"):

        if path.name.startswith("._"):
            continue

        if "__MACOSX" in path.parts:
            continue

        name = path.name.lower()
        parent = path.parent.name.upper()

        if parent == "NORMAL":
            rows.append((str(path), "normal"))
        elif parent == "PNEUMONIA" and "bacteria" in name:
            rows.append((str(path), "bacterial"))
        elif parent == "PNEUMONIA" and "virus" in name:
            rows.append((str(path), "viral"))

    df = pd.DataFrame(
        rows,
        columns=["path", "label"],
    )
    df["hash"] = df["path"].apply(md5)
    df = df.drop_duplicates("hash")
    return df

def build_dataset():

    covid = select_covid()
    kaggle = select_kaggle()

    parts = [covid]

    samples = [
        ("bacterial", N_BACT),
        ("viral", N_VIRAL),
        ("normal", N_NORMAL),
    ]

    for label, amount in samples:

        available = kaggle[
            kaggle["label"] == label
        ]

        if len(available) < amount:
            raise ValueError(
                f"Classe '{label}': solicitadas {amount} imagens, "
                f"mas existem somente {len(available)}."
            )

        selected = available.sample(
            amount,
            random_state=SEED,
        )

        parts.append(
            selected[["path", "label"]]
        )

    dataset = pd.concat(
        parts,
        ignore_index=True,
    )

    output = PROC / "selected_images.csv"

    dataset.to_csv(
        output,
        index=False,
    )

    print("\nDistribuição das classes:")
    print(dataset["label"].value_counts())

    print(f"\nTotal de imagens: {len(dataset)}")
    print(f"Arquivo salvo em: {output}")

    return dataset

if __name__ == "__main__":
    build_dataset()
