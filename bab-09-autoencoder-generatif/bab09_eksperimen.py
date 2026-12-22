"""Bab 9: PCA vs autoencoder (dimensi laten 1-4)
vs Isolation Forest untuk deteksi anomali, 3 seed."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

L = keras.layers
df = pd.read_csv("data/transaksi.csv")
X, y = df.drop(columns="penipuan").values, df.penipuan
hasil = {}
for s in range(3):
    lat, sisa = train_test_split(
        X[y == 0], test_size=.3, random_state=s)
    sk = StandardScaler().fit(lat)
    lat = sk.transform(lat)
    uji = sk.transform(np.r_[sisa, X[y == 1]])
    yu = np.r_[np.zeros(len(sisa)), np.ones(40)]
    skor = {"IsolationForest": -IsolationForest(
        random_state=s).fit(lat).score_samples(uji)}
    for k in [1, 2, 3, 4]:
        pca = PCA(k).fit(lat)
        z = pca.transform(uji)
        rek = pca.inverse_transform(z)
        skor[f"PCA k={k}"] = ((uji - rek) ** 2).sum(1)
        keras.utils.set_random_seed(s)
        ae = keras.Sequential([
            keras.Input((6,)), L.Dense(16, "relu"),
            L.Dense(k),                    # laten
            L.Dense(16, "relu"), L.Dense(6)])
        ae.compile("adam", "mse")
        ae.fit(lat, lat, epochs=60, verbose=0)
        rek = ae.predict(uji, verbose=0)
        skor[f"AE  k={k}"] = ((uji - rek) ** 2).sum(1)
    for nama, g in skor.items():
        hasil.setdefault(nama, []).append(
            [roc_auc_score(yu, g),
             average_precision_score(yu, g)])
print(f"{'model':<16}{'AUC':>12}{'AP':>13}")
for nama, v in sorted(hasil.items()):
    m, sd = np.mean(v, 0), np.std(v, 0)
    print(f"{nama:<16}{m[0]:>6.3f}±{sd[0]:.3f}"
          f"{m[1]:>7.3f}±{sd[1]:.3f}")
