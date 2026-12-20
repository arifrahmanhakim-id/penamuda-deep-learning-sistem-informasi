"""Bab 8: faktorisasi matriks satu faktor dengan
gradient descent pada matriks rating kecil."""
import numpy as np

n = np.nan
R = np.array([[5, 4, 1, n], [4, 5, n, 1],
              [1, n, 5, 4], [n, 1, 4, 5]]) - 3
eta, lam = 0.05, 0.02

# satu langkah tangan: pengguna A, produk kaos
p, q = 0.5, 0.4
e = R[0, 0] - p * q
p, q = (p + eta * (e * q - lam * p),
        q + eta * (e * p - lam * q))
print(f"galat {e:.2f} -> p {p:.4f}, q {q:.4f}")

rng = np.random.default_rng(8)
P, Q = rng.normal(0, .3, 4), rng.normal(0, .3, 4)
for epoch in range(1, 501):
    for u, i in np.argwhere(~np.isnan(R)):
        p, q = P[u], Q[i]
        e = R[u, i] - p * q
        P[u] = p + eta * (e * q - lam * p)
        Q[i] = q + eta * (e * p - lam * q)
    if epoch in (1, 10, 100, 500):
        g = R - np.outer(P, Q)          # galat
        rmse = np.sqrt(np.nanmean(g ** 2))
        print(f"epoch {epoch:3d}: RMSE {rmse:.4f}")
print("P:", P.round(2), " Q:", Q.round(2))
print("prediksi:\n", (np.outer(P, Q) + 3).round(2))
