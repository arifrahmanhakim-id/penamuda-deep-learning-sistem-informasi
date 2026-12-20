"""Bab 14: menjelaskan model C secara global
(permutation importance) dan lokal (satu pemohon)."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras
import numpy as np
import pandas as pd
from keras import layers
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/pinjaman.csv")
latih, uji = train_test_split(df, test_size=.4,
                              random_state=14)
ciri = ["gaji_juta", "lama_kerja", "telat_bayar"]
keras.utils.set_random_seed(14)
sk = StandardScaler().fit(latih[ciri])
m = keras.Sequential([keras.Input((3,)),
                      layers.Dense(8, "relu"),
                      layers.Dense(1, "sigmoid")])
m.compile(optimizer="adam",
          loss="binary_crossentropy")
m.fit(sk.transform(latih[ciri]), latih.lunas,
      epochs=30, verbose=0)


def f(X):                        # peluang lunas
    return m.predict(sk.transform(X), verbose=0)[:, 0]



X, y = uji[ciri].copy(), uji.lunas
auc = roc_auc_score(y, f(X))
print(f"AUC uji {auc:.3f}; penurunan bila diacak:")
rng = np.random.default_rng(14)
for k in ciri:
    Xa = X.copy()
    Xa[k] = rng.permutation(Xa[k].values)
    turun = auc - roc_auc_score(y, f(Xa))
    print(f"  {k:<12}{turun:.3f}")

# penjelasan lokal: ganti satu ciri dengan rata-rata
orang = pd.DataFrame([[4.0, 1.0, 3]], columns=ciri)
p = f(orang)[0]
print(f"pemohon {orang.values[0].tolist()}: "
      f"peluang lunas {p:.3f}")
for k in ciri:
    o = orang.copy()
    o[k] = latih[k].mean()
    print(f"  {k} = rerata {latih[k].mean():.2f}: "
          f"{f(o)[0]:.3f} ({f(o)[0] - p:+.3f})")
