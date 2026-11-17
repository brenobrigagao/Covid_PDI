import cv2
import numpy as np
import pandas as pd
from features import *

RESULTS.mkdir(exist_ok=True)
df = pd.read_csv(PROC / "selected_images.csv")
ok_rate = {}
rows = []
for lab, g in df.groupby("label"):
    flags, tiles = [], []
    for p in g.path:
        img = apply_clahe(load(p))
        mask, ok = segment_lungs(img)
        flags.append(ok)
        if len(tiles) < 6:
            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (0, 255, 0) if ok else (0, 0, 255), 2)
            tiles.append(cv2.resize(vis, (256, 256)))
    ok_rate[lab] = np.mean(flags)
    rows.append(np.hstack(tiles))
cv2.imwrite(str(RESULTS / "seg_check.png"), np.vstack(rows))
print("Taxa de segmentação bem-sucedida por classe:", ok_rate)
print("Verde = segmentou | Vermelho = fallback. Veja results/seg_check.png")