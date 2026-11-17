import hashlib
import pandas as pd
from config import *

PROC.mkdir(parents=True, exist_ok=True)


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


meta = pd.read_csv(COVID_DIR / "metadata.csv")
m = meta[
    meta["finding"].astype(str).str.contains("COVID-19", case=False, na=False)
    & (meta["view"] == "AP")
    & (meta["modality"] == "X-ray")
].copy()
m["path"] = m["filename"].apply(lambda f: str(COVID_DIR / "images" / f))
m = m[m["path"].apply(lambda p: Path(p).exists())]
m["hash"] = m["path"].apply(md5)
m = m.drop_duplicates("hash")
print(f"COVID AP disponíveis (sem duplicatas): {len(m)}")
if len(m) > N_COVID:
    m = m.sample(N_COVID, random_state=SEED)
covid = pd.DataFrame({"path": m["path"], "label": "covid"})

rows = []
for f in KAGGLE_DIR.rglob("*.jp*g"):
    name, parent = f.name.lower(), f.parent.name.upper()
    if parent == "NORMAL":
        rows.append((str(f), "normal"))
    elif parent == "PNEUMONIA" and "bacteria" in name:
        rows.append((str(f), "bacterial"))
    elif parent == "PNEUMONIA" and "virus" in name:
        rows.append((str(f), "viral"))
k = pd.DataFrame(rows, columns=["path", "label"])
k["hash"] = k["path"].apply(md5)
k = k.drop_duplicates("hash")

parts = [covid]
for lab, n in [("bacterial", N_BACT), ("viral", N_VIRAL), ("normal", N_NORMAL)]:
    parts.append(k[k.label == lab].sample(n, random_state=SEED)[["path", "label"]])

df = pd.concat(parts, ignore_index=True)
df.to_csv(PROC / "selected_images.csv", index=False)
print(df.label.value_counts())