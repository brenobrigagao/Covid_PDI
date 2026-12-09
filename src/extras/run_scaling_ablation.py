import pandas as pd

import src.evaluation as ev
from src.config import RESULTS, SEEDS
from src.models import get_models
from src.evaluation import load_features, feature_cols, run_binary, summarize


def main():
    RESULTS.mkdir(exist_ok=True, parents=True)
    df = load_features("original")
    cols = feature_cols(df, ["texture", "morph"])

    for other in ["bacterial", "normal", "viral"]:
        parts = []
        for scale in (True, False):
            # run_binary chama get_models(seed) do módulo evaluation
            ev.get_models = lambda seed, s=scale: get_models(seed, scale=s)
            res = run_binary(
                df, cols, "covid", other,
                seeds=SEEDS, models=["XGB-L", "KNN"], topk=0,
            )
            res["set"] = "com_scaler" if scale else "sem_scaler"
            parts.append(res)

        res = pd.concat(parts, ignore_index=True)
        res.to_csv(
            RESULTS / f"ablation_scaling_covid_vs_{other}_raw.csv", index=False
        )
        print(f"\n=== COVID vs {other} ===")
        print(summarize(res, by=("model", "set"), cols=["Acc(%)", "AUC"]))


if __name__ == "__main__":
    main()