from utils import *

SHAPE = ["area", "perimeter", "compactness", "thin_ratio"]
ALL = lambda d: feature_cols(d, ["texture", "morph"])
ALL_B = lambda d: feature_cols(d, ["texture", "lbp"])      # border não tem morfologia

# (descrição, variante, função de colunas, positiva, negativa)
EXPERIMENTS = [
    ("COVID vs normal | imagem inteira | todas",        "original", ALL,              "covid", "normal"),
    ("COVID vs normal | imagem inteira | só forma",     "original", lambda d: SHAPE,  "covid", "normal"),
    ("COVID vs normal | só FORA do pulmão (borda)",     "border",   ALL_B,            "covid", "normal"),
    ("COVID vs normal | só DENTRO do pulmão",           "lung",     ALL,              "covid", "normal"),
    ("bacteriana vs normal | só Kaggle | todas",        "original", ALL,              "bacterial", "normal"),
    ("bacteriana vs normal | só Kaggle | só forma",     "original", lambda d: SHAPE,  "bacterial", "normal"),
    ("viral vs bacteriana | só Kaggle | todas",         "original", ALL,              "viral", "bacterial"),
]

rows = []
for desc, variant, colfn, pos, neg in EXPERIMENTS:
    df = load_features(variant)
    res = run_binary(df, colfn(df), pos, neg, models=["XGB-L", "XGB-Tree"], topk=None)
    s = res.groupby("model")[["Acc(%)", "AUC"]].agg(["mean", "std"])
    for model in s.index:
        rows.append({"Experimento": desc, "Modelo": model,
                     "Acc(%)": f"{s.loc[model, ('Acc(%)', 'mean')]:.2f} ± {s.loc[model, ('Acc(%)', 'std')]:.2f}",
                     "AUC": f"{s.loc[model, ('AUC', 'mean')]:.3f} ± {s.loc[model, ('AUC', 'std')]:.3f}"})
    print("ok:", desc)

out = pd.DataFrame(rows)
RESULTS.mkdir(exist_ok=True)
out.to_csv(RESULTS / "control_experiment.csv", index=False)
print("\n", out.to_string(index=False))
print("""
COMO INTERPRETAR:
- Acurácia alta só com a BORDA (fora do pulmão) => o modelo identifica a ORIGEM da imagem, não a doença.
- Acurácia alta de bacteriana vs normal só com 'forma' dentro do Kaggle => forma/enquadramento é pista, não patologia.
- Queda de COVID vs normal de 'imagem inteira' para 'só dentro do pulmão' => parte do desempenho original era viés.
""")