"""Bab 7: suhu (temperature) pada softmax dan
pengambilan sampel kata berikutnya."""
import numpy as np

kata = np.array(["cepat", "rapi", "lambat"])
logit = np.array([2.0, 1.0, 0.0])
rng = np.random.default_rng(7)
for T in [0.5, 1.0, 2.0]:
    e = np.exp(logit / T)
    p = e / e.sum()
    ambil = rng.choice(kata, 1000, p=p)
    print(f"T={T}: peluang {p.round(4)}")
    print("  1000 sampel:",
          [int((ambil == k).sum()) for k in kata])
