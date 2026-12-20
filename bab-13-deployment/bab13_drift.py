"""Bab 13: memantau pergeseran data (drift) dengan
Population Stability Index (PSI)."""
import numpy as np
import pandas as pd


def psi(lama, baru, kotak=10):
    titik = np.linspace(0, 1, kotak + 1)
    batas = np.quantile(lama, titik)  # desil lama
    batas[0], batas[-1] = -np.inf, np.inf
    p = np.histogram(lama, batas)[0] / len(lama)
    q = np.histogram(baru, batas)[0] / len(baru)
    q = np.clip(q, 1e-4, None)        # hindari log 0
    return np.sum((q - p) * np.log(q / p))


# hitungan tangan: tiga kotak
p, q = np.array([.3, .4, .3]), np.array([.2, .4, .4])
print("PSI contoh:",
      np.sum((q - p) * np.log(q / p)).round(4))

df = pd.read_csv("data/transaksi.csv")
lama = df.nominal_log.values
rng = np.random.default_rng(13)
for bulan, geser in [("Januari", 0.0),
                     ("Februari", 0.1),
                     ("Maret (promo)", 0.6)]:
    baru = rng.normal(12 + geser, 0.7, 2000)
    nilai = psi(lama, baru)
    status = "stabil" if nilai < .1 else \
        "waspada" if nilai < .25 else "latih ulang"
    print(f"{bulan:<14} PSI {nilai:.3f}  {status}")
