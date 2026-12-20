"""Bab 15: garis dasar regresi logistik vs MLP tanpa
dan dengan regularisasi (L2, dropout, early
stopping); metrik pada 10% skor teratas."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras
import numpy as np
import pandas as pd
from keras import layers, regularizers
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/pelanggan.csv")
KOLOM = list(df.columns[:7])         # tanpa wilayah
sisa, uji = train_test_split(df, test_size=.2,
                             stratify=df.berhenti,
                             random_state=15)
latih, val = train_test_split(sisa, test_size=.25,
                              stratify=sisa.berhenti,
                              random_state=15)
sk = StandardScaler().fit(latih[KOLOM])
X = {n: sk.transform(d[KOLOM]) for n, d in
     [("latih", latih), ("val", val), ("uji", uji)]}
y = {"latih": latih.berhenti.values,
     "val": val.berhenti.values,
     "uji": uji.berhenti.values}
bobot = {0: 1, 1: (y["latih"] == 0).sum()
         / (y["latih"] == 1).sum()}


def nilai(nama, p):
    k = len(p) // 10                 # 10% teratas
    atas = y["uji"][np.argsort(-p)[:k]]
    auc = roc_auc_score(y["uji"], p)
    rec = atas.sum() / y["uji"].sum()
    print(f"{nama:<20}{auc:6.3f}{atas.mean():9.3f}"
          f"{rec:9.3f}")


print(f"{'model':<20}   AUC presisi   recall")
lr = LogisticRegression(class_weight=bobot)
nilai("logistik", lr.fit(X["latih"], y["latih"])
      .predict_proba(X["uji"])[:, 1])


def mlp(reg):
    keras.utils.set_random_seed(15)
    l2 = regularizers.l2(1e-3) if reg else None
    m = keras.Sequential([keras.Input((7,))])
    for _ in range(2):
        m.add(layers.Dense(64, "relu",
                           kernel_regularizer=l2))
        if reg:
            m.add(layers.Dropout(0.3))
    m.add(layers.Dense(1, "sigmoid"))
    m.compile(optimizer="adam",
              loss="binary_crossentropy")
    cb = [keras.callbacks.EarlyStopping(
        patience=10, restore_best_weights=True)] \
        if reg else []
    h = m.fit(X["latih"], y["latih"], epochs=100,
              batch_size=64, class_weight=bobot,
              validation_data=(X["val"], y["val"]),
              callbacks=cb, verbose=0)
    return m, len(h.history["loss"])


for reg in [False, True]:
    m, ep = mlp(reg)
    p = m.predict(X["uji"], verbose=0)[:, 0]
    nama = "MLP+reg" if reg else "MLP polos"
    nilai(f"{nama} ({ep} ep)", p)
print("parameter MLP:", m.count_params())
np.savez("model/churn-v1.npz", *m.get_weights(),
         rerata=sk.mean_, skala=sk.scale_)
uji.assign(peluang=p.round(4)).to_csv(
    "data/uji_peluang.csv", index=False)
