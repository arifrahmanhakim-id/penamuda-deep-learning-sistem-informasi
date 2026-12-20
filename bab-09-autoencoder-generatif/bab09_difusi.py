"""Bab 9: proses maju model difusi: data dirusak
derau sedikit demi sedikit sampai acak murni."""
import numpy as np

rng = np.random.default_rng(9)
beta = np.linspace(1e-4, 0.02, 1000)  # jadwal derau
abar = np.cumprod(1 - beta)           # alfa-bar
x0 = 1.5                              # data asli
for t in [1, 10, 100, 500, 1000]:
    a = abar[t - 1]
    eps = rng.normal(size=10000)         # derau
    xt = np.sqrt(a) * x0 + np.sqrt(1 - a) * eps
    print(f"t={t:4d}: alfa-bar {a:.4f}, rerata x_t",
          f"{xt.mean():.3f}, sd {xt.std():.3f}")
