"""Bab 9: data transaksi sintetis: 2.000 normal dan
40 penipuan dengan pola tidak wajar."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(9)
kolom = ["nominal_log", "jam", "jarak_km",
         "transaksi_24j", "umur_akun_th", "barang"]


def buat(n, penipuan):
    if penipuan:  # besar, dini hari, jauh, akun baru
        return np.c_[rng.normal(13.5, .8, n),
                     rng.uniform(0, 8, n),
                     rng.gamma(3, 30, n),
                     rng.poisson(5, n),
                     rng.uniform(0, 1, n),
                     rng.poisson(4, n) + 1]
    jam = np.clip(rng.normal(15, 4, n), 0, 23.9)
    return np.c_[rng.normal(12, .7, n), jam,
                 rng.gamma(2, 8, n),
                 rng.poisson(2, n),
                 rng.gamma(2, 1.5, n),
                 rng.poisson(2, n) + 1]


df = pd.DataFrame(np.r_[buat(2000, 0), buat(40, 1)],
                  columns=kolom).round(2)
df["penipuan"] = [0] * 2000 + [1] * 40
df.sample(frac=1, random_state=9).to_csv(
    "data/transaksi.csv", index=False)
print(df.groupby("penipuan").mean().round(1).T)
