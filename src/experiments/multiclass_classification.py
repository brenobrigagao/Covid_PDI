
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.preprocessing import LabelEncoder

from src.config import SEEDS, RESULTS
from src.models import get_models
from src.evaluation import (
    load_features,
    feature_cols,
    binary_metrics,
)

def main():
    df = load_features("original")
    cols = feature_cols(df, ["texture", "morph"])

    le = LabelEncoder()
    y = le.fit_transform(df["label"])
    X = df[cols]

    global_results = []
    per_class_results = []

    cm_total = np.zeros(
        (len(le.classes_), len(le.classes_)),
        dtype=int,
    )

    for seed in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(
            X,
            y,
            test_size=0.30,
            stratify=y,
            random_state=seed,
        )
        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed,
        )
        model = get_models(seed)["XGB-L"]
        cv_acc = cross_val_score(
            model,
            Xtr,
            ytr,
            cv=cv,
            scoring="accuracy",
        )

        model.fit(Xtr, ytr)

        prob = model.predict_proba(Xte)
        pred = prob.argmax(axis=1)

        acc = 100 * accuracy_score(yte, pred)
        auc = roc_auc_score(
            yte,
            prob,
            multi_class="ovr",
            average="macro",
        )

        global_results.append({
            "seed": seed,
            "Acc(%)": acc,
            "AUC": auc,
            "CV acc(%)": 100 * cv_acc.mean(),
        })

        cm = confusion_matrix(
            yte,
            pred,
            labels=np.arange(len(le.classes_)),
        )
        cm_total += cm

        pd.DataFrame(
            cm,
            index=le.classes_,
            columns=le.classes_,
        ).to_csv(
            RESULTS / f"multiclass_original_cm_seed_{seed}.csv"
        )

        for i, cls in enumerate(le.classes_):
            y_true_bin = (yte == i).astype(int)
            y_pred_bin = (pred == i).astype(int)

            metrics = binary_metrics(
                y_true_bin,
                y_pred_bin,
                prob[:, i],
            )
            per_class_results.append({
                "seed": seed,
                "Class": cls,
                **metrics,
            })

    g = pd.DataFrame(global_results)

    print("\n=== Multiclass XGB-L ===")
    print(f"Seeds: {len(SEEDS)}")

    for metric in ["Acc(%)", "AUC", "CV acc(%)"]:
        print(
            f"{metric}: "
            f"{g[metric].mean():.3f} ± "
            f"{g[metric].std():.3f}"
        )

    pc = pd.DataFrame(per_class_results)
    metric_cols = [
        "Sens(%)",
        "Spec(%)",
        "PPV(%)",
        "NPV(%)",
        "Acc(%)",
        "AUC",
    ]

    summary = (
        pc.groupby("Class")[metric_cols]
        .agg(["mean", "std"])
        .round(3)
    )

    print("\n=== Métricas por classe ===")
    print(summary)

    cm_df = pd.DataFrame(
        cm_total,
        index=le.classes_,
        columns=le.classes_,
    )

    print("\n=== Matriz de confusão acumulada ===")
    print(cm_df)

    RESULTS.mkdir(exist_ok=True, parents=True)

    g.to_csv(
        RESULTS / "multiclass_original_global.csv",
        index=False,
    )
    pc.to_csv(
        RESULTS / "multiclass_original_per_class_raw.csv",
        index=False,
    )
    summary.to_csv(
        RESULTS / "multiclass_original_per_class_summary.csv"
    )
    cm_df.to_csv(
        RESULTS / "multiclass_original_confusion.csv"
    )

if __name__ == "__main__":
    main()
