"""Bab 15: apakah MLP berregularisasi benar-benar
lebih baik daripada logistik? Lima pembagian data,
selisih berpasangan, dan uji t."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras
import numpy as np
import pandas as pd
from keras import layers, regularizers
from scipy.stats import ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/pelanggan.csv")
KOLOM = list(df.columns[:7])
X, y = df[KOLOM].values, df.berhenti.values


def mlp(Xl, yl, Xv, yv, bobot, seed):  # bab15_model
    keras.utils.set_random_seed(seed)
    l2 = regularizers.l2(1e-3)
    m = keras.Sequential([keras.Input((7,))])
    for _ in range(2):
        m.add(layers.Dense(64, "relu",
                           kernel_regularizer=l2))
        m.add(layers.Dropout(0.3))
    m.add(layers.Dense(1, "sigmoid"))
    m.compile("adam", "binary_crossentropy")
    henti = keras.callbacks.EarlyStopping(
        patience=10, restore_best_weights=True)
    m.fit(Xl, yl, epochs=100, batch_size=64,
          class_weight=bobot, callbacks=[henti],
          validation_data=(Xv, yv), verbose=0)
    return m


def presisi10(yu, p):
    return yu[np.argsort(-p)[:len(p) // 10]].mean()


h = []
print("seed  AUC-L  AUC-M  P10-L  P10-M")
for s in range(5):
    Xs, Xu, ys, yu = train_test_split(
        X, y, test_size=.2, stratify=y,
        random_state=s)
    Xl, Xv, yl, yv = train_test_split(
        Xs, ys, test_size=.25, stratify=ys,
        random_state=s)
    sk = StandardScaler().fit(Xl)
    Xl, Xv, Xu = map(sk.transform, (Xl, Xv, Xu))
    bobot = {0: 1, 1: (yl == 0).sum() / yl.sum()}
    pl = LogisticRegression(class_weight=bobot).fit(
        Xl, yl).predict_proba(Xu)[:, 1]
    pm = mlp(Xl, yl, Xv, yv, bobot, s).predict(
        Xu, verbose=0)[:, 0]
    h.append([roc_auc_score(yu, pl),
              roc_auc_score(yu, pm),
              presisi10(yu, pl), presisi10(yu, pm)])
    print(f"{s:>4}" + "".join(f"{v:>7.3f}"
                              for v in h[-1]))
h = np.array(h)
for nama, a in [("AUC", 0), ("P10", 2)]:
    d = h[:, a + 1] - h[:, a]        # MLP - logistik
    uji = ttest_rel(h[:, a + 1], h[:, a])
    print(f"{nama}: selisih {d.mean():+.3f}"
          f" ±{d.std(ddof=1):.3f},"
          f" p = {uji.pvalue:.4f}")
