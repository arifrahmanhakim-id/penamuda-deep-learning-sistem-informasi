"""Bab 6: kemiripan kosinus dan analogi kata pada
vektor embedding kecil."""
import numpy as np

E = {"bagus": [0.8, 0.6, 0.1],
     "mantap": [0.7, 0.7, 0.2],
     "rusak": [-0.6, -0.7, 0.3],
     "pria": [0.1, 0.9, 0.0],
     "wanita": [0.1, -0.9, 0.0],
     "raja": [0.9, 0.8, 0.1],
     "ratu": [0.9, -0.8, 0.1],
     "apel": [-0.5, 0.0, 0.9]}
E = {k: np.array(v) for k, v in E.items()}


def kos(a, b):
    panjang = np.linalg.norm(a) * np.linalg.norm(b)
    return a @ b / panjang


for a, b in [("bagus", "mantap"), ("bagus", "rusak")]:
    print(f"kos({a}, {b}) = {kos(E[a], E[b]):.4f}")

v = E["raja"] - E["pria"] + E["wanita"]
print("raja - pria + wanita =", v.round(2))
skor = {k: kos(v, e) for k, e in E.items()
        if k not in ("raja", "pria", "wanita")}
for k in sorted(skor, key=skor.get, reverse=True)[:3]:
    print(f"  {k:<7}{skor[k]:.4f}")
