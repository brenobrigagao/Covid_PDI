import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import RESULTS, SEEDS, TEST_SIZE
from src.evaluation import load_features, feature_cols
from src.models import get_models

TOP_K = 2


def main():
    RESULTS.mkdir(exist_ok=True, parents=True)
    df = load_features("original")
    cols = feature_cols(df, ["texture", "morph"])

    le = LabelEncoder()
    y = le.fit_transform(df["label"])
    X = df[cols]

    rows = []
    f_scores = []

    for seed in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=seed
        )

        F, _ = f_classif(Xtr, ytr)
        F = np.nan_to_num(F)
        f_scores.append(pd.Series(F, index=cols, name=seed))
        order = np.argsort(-F)
        top = [cols[i] for i in order[:TOP_K]]

        for name, feats in (("todos", cols), (f"top{TOP_K}", top)):
            model = get_models(seed)["XGB-L"]
            model.fit(Xtr[feats], ytr)
            prob = model.predict_proba(Xte[feats])
            pred = prob.argmax(axis=1)
            rows.append({
                "seed": seed,
                "set": name,
                "Acc(%)": 100 * accuracy_score(yte, pred),
                "AUC": roc_auc_score(
                    yte, prob, multi_class="ovr", average="macro"
                ),
                "features": ", ".join(feats) if name != "todos" else "",
            })

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "multiclass_anova_raw.csv", index=False)

    print("\n=== Multiclasse XGB-L: todos vs top 2 (ANOVA) ===")
    for s, g in res.groupby("set"):
        print(
            f"{s:>5}: Acc {g['Acc(%)'].mean():.2f} ± {g['Acc(%)'].std():.2f}"
            f" | AUC {g['AUC'].mean():.3f} ± {g['AUC'].std():.3f}"
        )

    ranking = (
        pd.concat(f_scores, axis=1).mean(axis=1)
        .sort_values(ascending=False)
        .rename("F_medio")
    )
    ranking.to_csv(RESULTS / "multiclass_anova_ranking.csv")
    print("\n=== Ranking médio por ANOVA (F) ===")
    print(ranking.head(10).round(1).to_string())


if __name__ == "__main__":
    main()