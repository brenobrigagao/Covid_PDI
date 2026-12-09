import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, mannwhitneyu
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import RESULTS, SEEDS, TEST_SIZE
from src.evaluation import load_features, feature_cols, feature_ranking
from src.models import get_models

N_BOOT = 2000


def auc_ci(y, p, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def auc_pvalue(y, p):
    # p-valor bicaudal de AUC = 0.5 (equivale ao teste de Mann-Whitney)
    return mannwhitneyu(p[y == 1], p[y == 0], alternative="two-sided").pvalue


def feature_tests(sub, cols, y, other):
    rows = []
    for c in cols:
        a = sub.loc[y == 1, c].values
        b = sub.loc[y == 0, c].values
        t, p = ttest_ind(a, b, equal_var=False)
        rows.append({"feature": c, "t": t, "p_value": p})
    tests = pd.DataFrame(rows)

    # ranking descritivo (conjunto completo) para comparar com a Fig. 1
    rank = feature_ranking(sub[cols], y)
    rank_df = pd.DataFrame(rank, columns=["feature", "abs_auc_minus_0.5"])
    out = rank_df.merge(tests, on="feature")
    out.to_csv(RESULTS / f"feature_stats_covid_vs_{other}.csv", index=False)

    print(f"\n=== COVID vs {other}: 8 melhores atributos ===")
    print(out.head(8).to_string(index=False))


def model_auc_stats(sub, cols, y, other):
    X = sub[cols]
    rows = []
    for seed in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=seed
        )
        model = get_models(seed)["XGB-L"]
        model.fit(Xtr, ytr)
        prob = model.predict_proba(Xte)[:, 1]
        lo, hi = auc_ci(yte, prob, seed=seed)
        rows.append({
            "seed": seed,
            "AUC": roc_auc_score(yte, prob),
            "AUC_lo": lo,
            "AUC_hi": hi,
            "p_value": auc_pvalue(yte, prob),
        })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"xgbl_auc_ci_covid_vs_{other}_raw.csv", index=False)

    print(
        f"\n=== COVID vs {other}: XGB-L, AUC (IC 95%) ===\n"
        f"AUC médio = {df['AUC'].mean():.3f} "
        f"(IC médio {df['AUC_lo'].mean():.3f} a {df['AUC_hi'].mean():.3f}); "
        f"p-valor mediano = {df['p_value'].median():.2e}"
    )


def main():
    RESULTS.mkdir(exist_ok=True, parents=True)
    df = load_features("original")
    cols = feature_cols(df, ["texture", "morph"])

    for other in ["bacterial", "normal", "viral"]:
        sub = df[df.label.isin(["covid", other])].reset_index(drop=True)
        y = (sub.label == "covid").astype(int).values
        feature_tests(sub, cols, y, other)
        model_auc_stats(sub, cols, y, other)


if __name__ == "__main__":
    main()