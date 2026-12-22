"""Bab 7: mengapa skor attention dibagi akar d_k.
Variansi skor, bobot terbesar, dan besar gradien
softmax untuk 1.000 kueri dan 10 kunci, 5 seed."""
import numpy as np
from scipy.special import softmax


def uji(d, skala, seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(1000, 1, d))
    K = rng.normal(size=(1000, 10, d))
    s = (q * K).sum(-1) / skala          # skor
    p = softmax(s, axis=1)
    J = np.eye(10) * p[:, None] - p[:, :, None] * \
        p[:, None, :]           # Jacobi softmax
    g = np.linalg.norm(J, axis=(1, 2))
    return s.var(), p.max(1).mean(), g.mean()


print("  d skala  var skor  bobot maks  gradien")
for d in [4, 16, 64, 256]:
    for nama, sk in [("1", 1), ("akar", d ** 0.5)]:
        r = np.array([uji(d, sk, i)
                      for i in range(5)])
        m, sd = r.mean(0), r.std(0)
        print(f"{d:>3} {nama:<5}{m[0]:>8.1f}"
              f"{m[1]:>8.3f}±{sd[1]:.3f}"
              f"{m[2]:>7.3f}±{sd[2]:.3f}")
