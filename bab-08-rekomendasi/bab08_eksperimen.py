"""Bab 8: banyak faktor laten k dan regularisasi
lambda pada faktorisasi matriks (ALS), 5 pembagian."""
import numpy as np
import pandas as pd

df = pd.read_csv("data/rating.csv")


def ridge(A, b, lam):                # Persamaan (8.8)
    k = A.shape[1]
    return np.linalg.solve(A.T @ A + lam * np.eye(k),
                           A.T @ b)


def als(R, M, k, lam, seed):
    rng = np.random.default_rng(seed)
    P = rng.normal(0, .1, (100, k))
    Q = rng.normal(0, .1, (20, k))
    for _ in range(30):              # bergantian
        for u in range(100):
            P[u] = ridge(Q[M[u]], R[u, M[u]], lam)
        for i in range(20):
            m = M[:, i]
            Q[i] = ridge(P[m], R[m, i], lam)
    return P @ Q.T


hasil = {}
for s in range(5):
    uji = np.random.default_rng(s).random(len(df))<.2
    a, b = df[~uji], df[uji]
    mu = a.rating.mean()
    R = np.zeros((100, 20))
    M = np.zeros((100, 20), bool)
    R[a.pengguna, a.produk] = a.rating - mu
    M[a.pengguna, a.produk] = True
    y = b.rating - mu

    def rmse(P):
        e = P[b.pengguna, b.produk] - y
        return np.sqrt((e ** 2).mean())

    bi = R.sum(0) / M.sum(0)        # rata-rata produk
    model = {"rata-rata produk": np.tile(bi, (100,1))}
    for k in [1, 2, 4, 8]:
        for lam in [0.1, 5]:
            model[f"k={k} lambda={lam}"] = als(
                R, M, k, lam, s)
    for nama, P in model.items():
        hasil.setdefault(nama, []).append(rmse(P))
for nama, v in hasil.items():
    print(f"{nama:<17} RMSE uji {np.mean(v):.3f}"
          f" ±{np.std(v):.3f}")
