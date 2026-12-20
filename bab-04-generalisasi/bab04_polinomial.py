"""Bab 4: underfit, pas, dan overfit dengan polinomial
derajat 1, 3, dan 9 pada 12 titik data."""
import numpy as np

rng = np.random.default_rng(1)
x_lat = np.linspace(0, 1, 12)
x_uji = np.sort(rng.uniform(0, 1, 100))
y_lat = np.sin(2 * np.pi * x_lat) \
    + rng.normal(0, 0.25, 12)
y_uji = np.sin(2 * np.pi * x_uji) \
    + rng.normal(0, 0.25, 100)
np.savetxt("data/poli_latih.csv", np.c_[x_lat, y_lat],
           delimiter=",", fmt="%.5f")

print("derajat  MSE latih  MSE uji")
for d in [1, 3, 9]:
    koef = np.polyfit(x_lat, y_lat, d)
    np.savetxt(f"data/poli_koef{d}.csv", koef)
    m_lat, m_uji = [
        np.mean((np.polyval(koef, x) - y) ** 2)
        for x, y in [(x_lat, y_lat), (x_uji, y_uji)]]
    print(f"{d:>7} {m_lat:>10.4f} {m_uji:>8.4f}")
