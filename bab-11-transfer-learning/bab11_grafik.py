"""Bab 11: akurasi menurut banyak contoh per kelas."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
N = [3, 5, 10, 20]
h = [json.load(open(f"data/hasil_{n}.json")) for n in N]
fig, ax = plt.subplots(figsize=(3.4, 1.8))
for nama, w, g in [("dari nol", "#9A9AA0", "o-"),
                   ("ekstraksi ciri", "#7B1E2B", "s-"),
                   ("fine-tuning", "#2F2F33", "^--")]:
    ax.plot(N, [x[nama] for x in h], g, color=w, ms=4,
            label=nama)
ax.set_xticks(N)
ax.set_xlabel("contoh latih per kelas (tugas sasaran)")
ax.set_ylabel("akurasi uji")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=.3)
fig.savefig("gambar/g11-01-kurva.png", dpi=300,
            bbox_inches="tight", pad_inches=.03)

# contoh foto sumber (0-4) dan sasaran (5-9)
import numpy as np
from sklearn.datasets import load_digits

d = load_digits()
X, y = d.images[..., None] / 16, d.target
rng = np.random.default_rng(11)


def foto(G, k=1):           # sama dengan bab11_transfer
    G = np.repeat(G, k, axis=0)
    g = rng.integers(-1, 2, (len(G), 2))
    G = np.stack([np.roll(a, tuple(s), (0, 1))
                  for a, s in zip(G, g)])
    return np.clip(G + rng.normal(0, .3, G.shape), 0, 1)


Xs, ys = foto(X[y < 5], 10), np.repeat(y[y < 5], 10)
Xt, yt = foto(X[y >= 5]), y[y >= 5]
fig, axs = plt.subplots(2, 5, figsize=(3.2, 1.45))
for k in range(5):
    for r, (A, B, c) in enumerate([(Xs, ys, k),
                                   (Xt, yt, k + 5)]):
        ax = axs[r, k]
        ax.imshow(A[np.flatnonzero(B == c)[0], ..., 0],
                  cmap="gray_r", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(str(c), fontsize=7, pad=2)
axs[0, 0].set_ylabel("sumber", fontsize=7)
axs[1, 0].set_ylabel("sasaran", fontsize=7)
fig.tight_layout(pad=.3)
fig.savefig("gambar/g11-02-contoh.png", dpi=300,
            bbox_inches="tight", pad_inches=.03)
