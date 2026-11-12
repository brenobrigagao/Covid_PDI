import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from config import *

METRICS = ["Sens(%)", "Spec(%)", "PPV(%)", "NPV(%)", "Acc(%)", "AUC"]


def get_models(seed=SEED):
    kw = dict(random_state=seed, n_jobs=-1)
    return {
        "XGB-L": make_pipeline(StandardScaler(), XGBClassifier(
            booster="gblinear", reg_lambda=0, reg_alpha=0, learning_rate=0.3, **kw)),
        "XGB-Tree": XGBClassifier(booster="gbtree", max_depth=30, learning_rate=0.3,
                                  gamma=1, min_child_weight=1, subsample=1, **kw),
        "CART": DecisionTreeClassifier(min_samples_split=20, ccp_alpha=0.01,
                                       max_depth=30, random_state=seed),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "NaiveBayes": GaussianNB(),
    }


def load_features(variant):
    df = pd.read_csv(PROC / f"features_{variant}.csv")
    return df.replace([np.inf, -np.inf], np.nan).fillna(0)


def feature_cols(df, groups):
    cols = []
    for g in groups:
        cols += [c for c in FEATURE_GROUPS[g] if c in df.columns]
    return cols


def feature_ranking(X, y):
    classes = np.unique(y)
    scores = {}
    for col in X.columns:
        if len(classes) == 2:
            scores[col] = abs(roc_auc_score(y, X[col]) - 0.5)
        else:
            scores[col] = max(abs(roc_auc_score((y == c).astype(int), X[col]) - 0.5)
                              for c in classes)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def binary_metrics(y_true, y_pred, y_prob):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    d = lambda a, b: 100 * a / b if b else float("nan")
    return {"Sens(%)": d(tp, tp + fn), "Spec(%)": d(tn, tn + fp),
            "PPV(%)": d(tp, tp + fp), "NPV(%)": d(tn, tn + fn),
            "Acc(%)": d(tp + tn, tp + tn + fp + fn),
            "AUC": roc_auc_score(y_true, y_prob)}


def run_binary(df, cols, pos, neg, seeds=SEEDS, models=None, topk=4, use_cv=False):
    sub = df[df.label.isin([pos, neg])].reset_index(drop=True)
    y = (sub.label == pos).astype(int).values
    X = sub[cols]
    rows = []
    for seed in seeds:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE,
                                              stratify=y, random_state=seed)
        top = [f for f, _ in feature_ranking(Xtr, ytr)[:topk]] if topk else None
        for name, model in get_models(seed).items():
            if models and name not in models:
                continue
            extra = {}
            if use_cv:
                cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
                extra["CV acc(%)"] = 100 * cross_val_score(model, Xtr, ytr, cv=cv).mean()
            model.fit(Xtr, ytr)
            r = binary_metrics(yte, model.predict(Xte), model.predict_proba(Xte)[:, 1])
            rows.append({"seed": seed, "model": name, "set": "all", **r, **extra})
            if top:
                model.fit(Xtr[top], ytr)
                r = binary_metrics(yte, model.predict(Xte[top]),
                                   model.predict_proba(Xte[top])[:, 1])
                rows.append({"seed": seed, "model": name, "set": f"top{topk}", **r})
    return pd.DataFrame(rows)


def summarize(res, by=("model", "set"), cols=METRICS):
    cols = [c for c in cols if c in res.columns]
    g = res.groupby(list(by))[cols]
    return g.mean().round(2).astype(str) + " ± " + g.std().round(2).astype(str)