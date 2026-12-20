"""Bab 8: grafik matriks rating, perbandingan model,
dan embedding produk hasil NCF."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"
PETA = LinearSegmentedColormap.from_list(
    "m", ["#F2E4E6", MARUN])


def simpan(fig, nama):
    fig.tight_layout(pad=.3)
    fig.savefig(f"gambar/{nama}", bbox_inches="tight",
                pad_inches=.03, dpi=300)


# 1. matriks rating 30 pengguna pertama
df = pd.read_csv("data/rating.csv")
M = np.full((100, 20), np.nan)
M[df.pengguna, df.produk] = df.rating
fig, ax = plt.subplots(figsize=(3.4, 2.4))
gb = ax.imshow(M[:30], cmap=PETA, vmin=1, vmax=5,
               aspect="auto")
ax.set_facecolor("white")
ax.set_xticks(range(0, 20, 2))
ax.set_xlabel("produk (0 sampai 9 fashion, "
              "10 sampai 19 elektronik)")
ax.set_ylabel("pengguna")
ax.axvline(9.5, color=GELAP, lw=.8)
fig.colorbar(gb, ax=ax, label="rating", shrink=.8)
simpan(fig, "g8-01-matriks.png")

# 2. embedding produk NCF diproyeksikan ke 2 dimensi
Z = PCA(2).fit_transform(np.load("data/q_NCF.npy"))
fig, ax = plt.subplots(figsize=(3.0, 2.0))
for s, w, lab in [(slice(0, 10), MARUN, "fashion"),
                  (slice(10, 20), GELAP, "elektronik")]:
    ax.scatter(*Z[s].T, s=14, color=w, label=lab)
ax.set_xlabel("komponen utama 1")
ax.set_ylabel("komponen utama 2")
ax.set_xticks([])
ax.set_yticks([])
ax.legend(frameon=False)
simpan(fig, "g8-02-embedding.png")
