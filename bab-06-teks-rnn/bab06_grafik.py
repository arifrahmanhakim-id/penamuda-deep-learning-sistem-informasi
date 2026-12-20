"""Bab 6: grafik bag-of-words, analogi embedding,
gradien menghilang, kurva belajar, dan embedding
yang dipelajari LSTM."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"
PETA = LinearSegmentedColormap.from_list(
    "m", ["#FFFFFF", "#E9C9CE", MARUN])


def simpan(fig, nama):
    fig.tight_layout(pad=.3)
    fig.savefig(f"gambar/{nama}", bbox_inches="tight",
                pad_inches=.03)


# 1. bag-of-words
kata = ["bagus", "barangnya", "cepat", "lambat",
        "pelayanan", "pengiriman", "ramah", "tidak"]
X = np.array([[1, 1, 1, 0, 0, 1, 0, 0],
              [1, 1, 0, 1, 0, 1, 0, 1],
              [0, 0, 1, 0, 1, 0, 1, 0]])
fig, ax = plt.subplots(figsize=(3.27, 1.25), dpi=200)
ax.imshow(X, cmap=PETA, vmin=0, vmax=1.2)
for (i, j), v in np.ndenumerate(X):
    ax.text(j, i, v, ha="center", va="center",
            color="white" if v else GELAP, fontsize=7)
ax.set_xticks(range(8), kata, rotation=35, ha="right",
              fontsize=6.5)
ax.set_yticks(range(3), ["ulasan 1", "ulasan 2",
                         "ulasan 3"], fontsize=6.5)
simpan(fig, "g6-01-bow.png")

# 2. analogi raja - pria + wanita (dua sumbu pertama)
E = {"pria": (0.1, 0.9), "wanita": (0.1, -0.9),
     "raja": (0.9, 0.8), "ratu": (0.9, -0.8)}
fig, ax = plt.subplots(figsize=(2.6, 2.0), dpi=200)
for k, (x, y) in E.items():
    ax.plot(x, y, "o", color=MARUN if k == "ratu"
            else GELAP, ms=4)
    ax.annotate(k, (x, y), xytext=(5, 3),
                textcoords="offset points", fontsize=7)
for a, b in [("pria", "raja"), ("wanita", "ratu")]:
    ax.annotate("", E[b], E[a], arrowprops=dict(
        arrowstyle="->", color=ABU, lw=1))
ax.set_xlim(-.2, 1.3)
ax.set_ylim(-1.2, 1.2)
ax.set_xlabel("sumbu 1 (kebangsawanan)")
ax.set_ylabel("sumbu 2 (jenis kelamin)")
ax.spines[["top", "right"]].set_visible(False)
simpan(fig, "g6-02-analogi.png")

# 3. gradien menghilang/meledak: |w|^T
T = np.arange(1, 21)
fig, ax = plt.subplots(figsize=(3.27, 1.7), dpi=200)
for w, warna, gaya in [(0.5, ABU, ":"), (0.8, MARUN, "-"),
                       (1.2, GELAP, "--")]:
    ax.plot(T, w ** T, gaya, color=warna, lw=1.1,
            label=f"faktor {w}".replace(".", ","))
ax.set_yscale("log")
ax.set_xlabel("banyak langkah waktu yang dilalui")
ax.set_ylabel("besar gradien relatif")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
simpan(fig, "g6-03-gradien.png")

# 4. kurva belajar
r = json.load(open("data/riwayat.json"))
fig, ax = plt.subplots(figsize=(3.27, 1.7), dpi=200)
for n, warna in [("rata-rata", ABU), ("LSTM", MARUN)]:
    ax.plot(r[n]["val_accuracy"], color=warna, lw=1.1,
            label=n)
ax.set_xlabel("epoch")
ax.set_ylabel("akurasi validasi")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
simpan(fig, "g6-04-kurva.png")

# 5. embedding yang dipelajari LSTM (PCA 2 dimensi)
d = np.load("data/embedding.npz")
baik = ["bagus", "cepat", "rapi", "awet", "ramah",
        "sesuai", "mantap", "memuaskan"]
buruk = ["jelek", "lambat", "rusak", "kotor", "kasar",
         "mengecewakan", "lecet", "palsu"]
idx = {k: i for i, k in enumerate(d["kata"])}
pilih = [k for k in baik + buruk + ["tidak"] if k in idx]
V = d["E"][[idx[k] for k in pilih]]
V = V - V.mean(axis=0)
_, _, Vt = np.linalg.svd(V, full_matrices=False)
P = V @ Vt[:2].T
fig, ax = plt.subplots(figsize=(3.27, 2.1), dpi=200)
for k, (x, y) in zip(pilih, P):
    warna = MARUN if k in baik else (
        GELAP if k in buruk else "#C98C95")
    ax.plot(x, y, "o", color=warna, ms=3)
    ax.annotate(k, (x, y), xytext=(3, 2), fontsize=6,
                textcoords="offset points", color=warna)
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel("komponen utama 1")
ax.set_ylabel("komponen utama 2")
simpan(fig, "g6-05-embedding.png")
