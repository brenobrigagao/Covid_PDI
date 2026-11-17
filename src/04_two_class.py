import sys
from utils import *

variant = sys.argv[1] if len(sys.argv) > 1 else "original"
df = load_features(variant)
cols = feature_cols(df, ["texture", "morph"])     
RESULTS.mkdir(exist_ok=True)

for other in ["normal", "bacterial", "viral"]:
    res = run_binary(df, cols, "covid", other, use_cv=True)
    res.to_csv(RESULTS / f"two_class_{variant}_covid_vs_{other}_raw.csv", index=False)
    summ = summarize(res, cols=METRICS + ["CV acc(%)"])
    summ.to_csv(RESULTS / f"two_class_{variant}_covid_vs_{other}.csv")
    print(f"\n=== [{variant}] COVID-19 vs {other} ({len(SEEDS)} sementes) ===")
    print(summ)