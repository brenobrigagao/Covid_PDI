
from src.config import PROC, RESULTS, SEEDS
from src.evaluation import (
    load_features,
    feature_cols,
    run_binary,
    summarize,
)
from src.config import FEATURE_GROUPS


def main():
    df = load_features("original")
    cols = feature_cols(
        df,
        ["texture", "morph"],
    )
    for other in ["normal", "bacterial", "viral"]:
        result = run_binary(
            df,
            cols,
            "covid",
            other,
            seeds=SEEDS,
            topk=4,
            use_cv=True,
        )
        raw_path = RESULTS / f"binary_covid_vs_{other}_raw.csv"
        result.to_csv(raw_path, index=False)
        summary = summarize(
            result,
            by=("model", "set"),
        )
        summary.to_csv(
            RESULTS / f"binary_covid_vs_{other}_summary.csv"
        )
        print(f"\nCOVID vs {other}")
        print(summary)

if __name__ == "__main__":
    main()
