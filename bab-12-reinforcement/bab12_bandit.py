"""Bab 12: multi-armed bandit epsilon-greedy untuk
memilih satu dari tiga variasi spanduk promo."""
import numpy as np

rng = np.random.default_rng(12)
peluang = [0.04, 0.05, 0.08]   # tidak diketahui
for eps in [1.0, 0.1]:          # 1.0 = selalu acak
    n, nilai, klik = np.zeros(3), np.zeros(3), 0
    for _ in range(10000):      # 10.000 pengunjung
        if rng.random() < eps:
            a = rng.integers(3)             # jelajah
        else:
            a = int(np.argmax(nilai))   # manfaatkan
        r = rng.random() < peluang[a]       # klik?
        n[a] += 1
        nilai[a] += (r - nilai[a]) / n[a]  # rerata
        klik += r
    print(f"eps={eps}: klik {klik},",
          f"tayang {n.astype(int)}")
    print("  perkiraan peluang klik", nilai.round(3))
