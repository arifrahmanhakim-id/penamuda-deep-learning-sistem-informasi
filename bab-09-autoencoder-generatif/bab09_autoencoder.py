"""Bab 9: autoencoder dilatih hanya dengan transaksi
normal; galat rekonstruksi besar = dicurigai."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

# hitungan tangan: autoencoder linear 2 -> 1 -> 2
we, wd = np.array([.6, .8]), np.array([.9, .5])
for x in [np.array([1, .5]), np.array([1, -1])]:
    xh = (x @ we) * wd
    print(x, "->", xh.round(2), "galat",
          ((x - xh) ** 2).mean().round(4))

df = pd.read_csv("data/transaksi.csv")
X, y = df.drop(columns="penipuan").values, df.penipuan
normal = X[y == 0]
latih, sisa = train_test_split(normal, test_size=.3,
                               random_state=9)
uji = np.r_[sisa, X[y == 1]]
y_uji = np.r_[np.zeros(len(sisa)), np.ones(40)]
sk = StandardScaler().fit(latih)
latih, uji = sk.transform(latih), sk.transform(uji)

keras.utils.set_random_seed(9)
L = keras.layers
ae = keras.Sequential([
    keras.Input((6,)),
    L.Dense(4, "relu"), L.Dense(2),      # encoder
    L.Dense(4, "relu"), L.Dense(6)])     # decoder
ae.compile(loss="mse", optimizer="adam")
ae.fit(latih, latih, epochs=100, batch_size=32,
       verbose=0)


def galat(A):
    Ah = ae.predict(A, verbose=0)    # rekonstruksi
    return ((A - Ah) ** 2).mean(axis=1)


g_latih, g_uji = galat(latih), galat(uji)
batas = np.percentile(g_latih, 99)
pred = g_uji > batas
print(f"parameter {ae.count_params()},",
      f"batas galat {batas:.3f}")
print("rata-rata galat normal",
      f"{g_uji[y_uji == 0].mean():.3f}, penipuan",
      f"{g_uji[y_uji == 1].mean():.3f}")
print("matriks kebingungan:\n",
      confusion_matrix(y_uji, pred))
print(f"AUC {roc_auc_score(y_uji, g_uji):.4f}")
np.savez("data/galat.npz", g=g_uji, y=y_uji, b=batas)
