import sys
import pandas as pd
from tqdm import tqdm
from features import *

variants = sys.argv[1:] or VARIANTS
df = pd.read_csv(PROC / "selected_images.csv")

for variant in variants:
    rows = [extract(p, variant) for p in tqdm(df.path, desc=variant)]
    out = pd.concat([df, pd.DataFrame(rows)], axis=1)
    out.to_csv(PROC / f"features_{variant}.csv", index=False)
    print(variant, out.shape)