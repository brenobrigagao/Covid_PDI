"""src/models.py  (substitui o arquivo atual)

Igual ao original, mas com o parâmetro `scale`.
`scale=True` (padrão) mantém exatamente o comportamento anterior.
`scale=False` remove o StandardScaler do XGB-L e do KNN.
"""
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import SEED


def _maybe_scale(model, scale):
    return make_pipeline(StandardScaler(), model) if scale else model


def get_models(seed=SEED, scale=True):
    common = {
        "random_state": seed,
        "n_jobs": -1,
    }

    return {
        "XGB-L": _maybe_scale(
            XGBClassifier(
                booster="gblinear",
                reg_lambda=0,
                reg_alpha=0,
                learning_rate=0.3,
                **common,
            ),
            scale,
        ),

        "XGB-Tree": XGBClassifier(
            booster="gbtree",
            max_depth=30,
            learning_rate=0.3,
            gamma=1,
            min_child_weight=1,
            subsample=1,
            **common,
        ),

        "CART": DecisionTreeClassifier(
            min_samples_split=20,
            ccp_alpha=0.01,
            max_depth=30,
            random_state=seed,
        ),

        "KNN": _maybe_scale(KNeighborsClassifier(n_neighbors=5), scale),

        "NaiveBayes": GaussianNB(),
    }