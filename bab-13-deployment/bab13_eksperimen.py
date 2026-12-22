"""Bab 13: kepekaan PSI dan uji KS terhadap besar
pergeseran dan banyak data baru, 200 ulangan."""
import numpy as np
from scipy.stats import ks_2samp


def psi(lama, baru, kotak=10):      # = bab13_drift.py
    titik = np.linspace(0, 1, kotak + 1)
    batas = np.quantile(lama, titik)
    batas[0], batas[-1] = -np.inf, np.inf
    p = np.histogram(lama, batas)[0] / len(lama)
    q = np.histogram(baru, batas)[0] / len(baru)
    q = np.clip(q, 1e-4, None)
    return np.sum((q - p) * np.log(q / p))


rng = np.random.default_rng(13)
lama = rng.normal(0, 1, 2000)        # data acuan
print("geser    m   rerata PSI  alarm PSI  alarm KS")
for d in [0, 0.05, 0.2, 0.5]:        # satuan sigma
    for m in [200, 2000, 20000]:
        h = []
        for _ in range(200):
            baru = rng.normal(d, 1, m)
            h.append([psi(lama, baru),
                      ks_2samp(lama, baru).pvalue])
        h = np.array(h)
        print(f"{d:>5} {m:>5} {h[:, 0].mean():>10.3f}"
              f"{(h[:, 0] > .1).mean():>10.0%}"
              f"{(h[:, 1] < .05).mean():>10.0%}")
