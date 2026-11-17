import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from utils import *

variant = sys.argv[1] if len(sys.argv) > 1 else "original"
df = load_features(variant)
cols = feature_cols(df, ["texture", "morph"])
le = LabelEncoder()
y = le.fit_transform(df.label)
X = df[cols]

per_class, glob = [], []
cm_total = np.zeros((len(le.classes_),) * 2, int)
for seed in SEEDS:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE,
                                          stratify=y, random_state=seed)
    model = get_models(seed)["XGB-L"]
    model.fit(Xtr, ytr)
    prob = model.predict_proba(Xte)
    pred = prob.argmax(1)
    glob.append({"seed": seed, "Acc(%)": 100 * accuracy_score(yte, pred),
                 "AUC": roc_auc_score(yte, prob, multi_class="ovr", average="macro")})
    cm_total += confusion_matrix(yte, pred, labels=range(len(le.classes_)))
    for i, cls in enumerate(le.classes_):
        r = binary_metrics((yte == i).astype(int), (pred == i).astype(int), prob[:, i])
        per_class.append({"Class": cls, **r})

g = pd.DataFrame(glob)
print(f"\n=== [{variant}] Multiclasse XGB-L ({len(SEEDS)} sementes) ===")
print(f"Acurácia combinada: {g['Acc(%)'].mean():.2f} ± {g['Acc(%)'].std():.2f}")
print(f"AUC combinada:      {g['AUC'].mean():.3f} ± {g['AUC'].std():.3f}")
summ = summarize(pd.DataFrame(per_class), by=("Class",))
print(summ)
cm = pd.DataFrame(cm_total, index=le.classes_, columns=le.classes_)
print("\nMatriz de confusão (soma das sementes):\n", cm)

RESULTS.mkdir(exist_ok=True)
g.to_csv(RESULTS / f"multiclass_{variant}_global.csv", index=False)
summ.to_csv(RESULTS / f"multiclass_{variant}_per_class.csv")
cm.to_csv(RESULTS / f"multiclass_{variant}_confusion.csv")