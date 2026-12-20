"""Bab 8: data rating sintetis PT Niaga Nusantara:
100 pengguna x 20 produk, selera tersembunyi dua
dimensi (fashion, elektronik), 50% rating terisi."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(8)
produk = pd.DataFrame({
    "produk": [f"P{j:02d}" for j in range(20)],
    "kategori": ["fashion"] * 10
    + ["elektronik"] * 10})
selera = rng.normal(0, 1, (100, 2))       # pengguna
ciri = np.repeat([[1, -.3], [-.3, 1]], 10, axis=0) \
    + rng.normal(0, .3, (20, 2))         # produk
bias = rng.normal(0, .4, 20)             # mutu produk
acak = rng.normal(0, .4, (100, 20))
R = 3 + selera @ ciri.T + bias + acak
R = np.clip(np.rint(R), 1, 5).astype(int)
u, p = np.nonzero(rng.random((100, 20)) < .5)
pd.DataFrame({"pengguna": u, "produk": p,
              "rating": R[u, p]}).to_csv(
    "data/rating.csv", index=False)
produk.to_csv("data/produk.csv", index=False)
print(len(u), "rating; sebaran:",
      np.bincount(R[u, p], minlength=6)[1:])
