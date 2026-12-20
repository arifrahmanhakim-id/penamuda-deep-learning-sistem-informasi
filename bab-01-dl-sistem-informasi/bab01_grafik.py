"""Bab 1: grafik akurasi terhadap ukuran data dan
diagram himpunan AI, ML, DL."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"

d = np.loadtxt("data/ukuran_data.csv", delimiter=",",
               skiprows=1)
fig, ax = plt.subplots(figsize=(3.27, 2.1), dpi=200)
ax.plot(d[:, 0], d[:, 1], "s--", color=ABU, ms=4,
        label="regresi logistik (klasik)")
ax.plot(d[:, 0], d[:, 2], "o-", color=MARUN, ms=4,
        label="jaringan saraf 2 lapisan")
ax.set_xscale("log")
ax.set_xlabel("banyak data latih (skala log)")
ax.set_ylabel("akurasi data uji")
ax.set_ylim(0.75, 1.0)
ax.legend(frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g1-02-ukuran-data.png")

fig, ax = plt.subplots(figsize=(3.27, 2.3), dpi=200)
for (w, h, y0), warna, teks, ty in [
        ((3.2, 2.2, 0), "#EDE7E8", "Kecerdasan Buatan (AI)", .9),
        ((2.4, 1.5, -.3), "#D9D9DD", "Pembelajaran Mesin (ML)",
         .25),
        ((1.5, .75, -.6), MARUN, "Deep Learning (DL)", -.6)]:
    ax.add_patch(Ellipse((0, y0), w, h, color=warna,
                         ec=GELAP, lw=.6))
    ax.text(0, ty, teks, ha="center", va="center",
            fontsize=7.5, weight="bold",
            color="white" if warna == MARUN else GELAP)
ax.set_xlim(-1.7, 1.7)
ax.set_ylim(-1.15, 1.15)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
fig.savefig("gambar/g1-01-ai-ml-dl.png")
