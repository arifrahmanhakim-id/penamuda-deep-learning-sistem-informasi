"""Bab 8: collaborative filtering berbasis pengguna
(nan = belum memberi rating) dan content-based."""
import numpy as np
import pandas as pd

n = np.nan
R = pd.DataFrame([[5, 4, 1, n], [4, 5, n, 1],
                  [1, n, 5, 4], [n, 1, 4, 5]],
                 index=list("ABCD"),
                 columns=["kaos", "jaket", "headset",
                          "mouse"])
S = R - 3                    # suka +, tidak suka -


def kos(a, b):               # hanya produk yang sama
    m = a.notna() & b.notna()
    a, b = a[m], b[m]
    return a @ b / np.sqrt((a @ a) * (b @ b))


sim = pd.Series({u: kos(S.loc["A"], S.loc[u])
                 for u in "BCD"})
print("kemiripan A:", sim.round(4).to_dict())
r = S.loc[sim.index, "mouse"]
pred = (sim * r).sum() / sim.abs().sum()
print(f"prediksi A-mouse: {pred:.4f} + 3",
      f"= {pred + 3:.4f}")

# content-based: ciri [fashion, elektronik, murah]
ciri = pd.DataFrame([[1, 0, 1], [1, 0, 0], [0, 1, 1],
                     [0, 1, 0], [1, 0, 1], [0, 1, 1]],
                    index=["kaos", "jaket", "headset",
                           "mouse", "topi", "kabel"])
profil = ciri.loc[R.columns[R.loc["A"] >= 4]].mean()
print("profil A:", profil.values)
for k in ["topi", "kabel"]:
    print(f"kos(A, {k}) =",
          f"{kos(profil, ciri.loc[k]):.4f}")
