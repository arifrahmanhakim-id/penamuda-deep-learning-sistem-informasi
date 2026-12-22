"""Bab 10: kurva belajar logistik vs MLP, dan manfaat
bersih pada ambang 0,5 vs ambang C/R, 3 seed."""
import warnings

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")      # konvergensi
R, C = 2e6, 5e4                 # Persamaan (10.2)
X, y = make_classification(
    20000, n_features=10, n_informative=6,
    weights=[.97], class_sep=.8, random_state=10)
Xu, yu = X[16000:], y[16000:]        # uji tetap 4.000


def manfaat(p, ambang):              # juta rupiah
    tanda = p > ambang
    return (tanda & (yu == 1)).sum() * R / 1e6 \
        - tanda.sum() * C / 1e6


model = {"logistik": LogisticRegression(),
         "MLP": MLPClassifier((32, 16), max_iter=500)}
print("    n model       AUC      @0,5     @C/R")
for n in [250, 1000, 4000, 16000]:
    for nama, m in model.items():
        h = []
        for s in range(3):
            idx = np.random.default_rng(s).choice(
                16000, n, replace=False)
            m.set_params(**{"random_state": s})
            pl = make_pipeline(StandardScaler(), m)
            pl.fit(X[idx], y[idx])
            p = pl.predict_proba(Xu)[:, 1]
            h.append([roc_auc_score(yu, p),
                      manfaat(p, .5),
                      manfaat(p, C / R)])
        a, sd = np.mean(h, 0), np.std(h, 0)
        print(f"{n:>5} {nama:<9}"
              f"{a[0]:.3f}±{sd[0]:.2f}"
              f"{a[1]:>5.0f}±{sd[1]:<3.0f}"
              f"{a[2]:>5.0f}±{sd[2]:.0f}")
