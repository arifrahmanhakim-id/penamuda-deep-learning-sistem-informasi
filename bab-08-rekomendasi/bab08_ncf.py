"""Bab 8: faktorisasi matriks (MF) dan Neural
Collaborative Filtering (NCF) dengan Keras."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow import keras

L = keras.layers
df = pd.read_csv("data/rating.csv")
latih, uji = train_test_split(df, test_size=.2,
                              random_state=8)
mu = latih.rating.mean()
U, I = np.indices((100, 20))      # semua pasangan


def rmse(y, d):
    return np.sqrt(((y - d.rating) ** 2).mean())


def bangun(jenis):
    keras.utils.set_random_seed(8)
    u, i = keras.Input((1,)), keras.Input((1,))
    p = L.Flatten()(L.Embedding(100, 4)(u))
    q = L.Flatten()(L.Embedding(20, 4)(i))
    if jenis == "MF":
        h = L.Dot(1)([p, q])
    else:
        h = L.Concatenate()([p, q])
        h = L.Dense(16, "relu")(h)
    m = keras.Model([u, i], L.Dense(1)(h))
    m.compile(loss="mse", optimizer="adam")
    m.fit([latih.pengguna, latih.produk],
          latih.rating - mu, epochs=60,
          batch_size=16, verbose=0)
    return m


def top3(skor):                   # skor: 100 x 20
    skor[latih.pengguna, latih.produk] = -np.inf
    pr, rc = [], []
    suka = uji[uji.rating >= 4]  # relevan: >= 4
    for u, d in suka.groupby("pengguna"):
        atas = np.argsort(-skor[u])[:3]
        kena = np.isin(atas, d.produk).sum()
        pr.append(kena / 3)
        rc.append(kena / len(d))
    return (f"P@3 {np.mean(pr):.3f},"
            f" R@3 {np.mean(rc):.3f}")


print(f"rata-rata: RMSE {rmse(mu, uji):.3f}")
populer = latih.groupby("produk").rating.mean()
print("populer:", top3(np.tile(populer, (100, 1))))
for jenis in ["MF", "NCF"]:
    m = bangun(jenis)
    s = m.predict([U.ravel(), I.ravel()], verbose=0)
    s = s.reshape(100, 20) + mu
    e = rmse(s[uji.pengguna, uji.produk], uji)
    print(f"{jenis}: parameter {m.count_params()},",
          f"RMSE {e:.3f},", top3(s))
    Q = m.layers[3].get_weights()[0]  # emb. produk
    np.save(f"data/q_{jenis}.npy", Q)
