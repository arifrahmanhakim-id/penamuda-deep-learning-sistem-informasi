"""Bab 15: data sintetis 20.000 pelanggan PT Niaga
Nusantara. Label `berhenti` = tidak belanja 90 hari
setelah tanggal potong."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(15)
n = 20000
df = pd.DataFrame({
    "lama_bulan": rng.integers(1, 61, n),
    "transaksi_3bln": rng.poisson(4, n),
    "belanja_juta": rng.gamma(2, .6, n).round(2),
    "hari_terakhir": rng.integers(0, 90, n),
    "keluhan": rng.poisson(.4, n),
    "pakai_voucer": rng.binomial(1, .35, n),
    "aplikasi": rng.binomial(1, .6, n),
    "wilayah": np.where(rng.random(n) < .35,
                        "daerah", "kota"),
})
baru = df.lama_bulan < 12        # pelanggan baru
z = (-2.0 - .02 * df.lama_bulan
     - .25 * df.transaksi_3bln - .3 * df.belanja_juta
     + 2.5 * (df.hari_terakhir > 60)  # lama absen
     + .2 * df.keluhan + 1.5 * df.keluhan * baru
     - .5 * df.aplikasi
     + .2 * (df.wilayah == "daerah"))
p = 1 / (1 + np.exp(-z))
df["berhenti"] = (rng.random(n) < p).astype(int)
df.to_csv("data/pelanggan.csv", index=False)
print(df.shape, "berhenti:",
      df.berhenti.mean().round(3))
print(df.groupby("wilayah").berhenti.mean().round(3))
