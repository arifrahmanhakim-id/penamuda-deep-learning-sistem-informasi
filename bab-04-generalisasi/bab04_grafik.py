"""Bab 4: grafik polinomial, k-fold, kurva belajar,
dan augmentasi."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"
MMUDA = "#E9C9CE"

# 1. underfit - pas - overfit
d = np.loadtxt("data/poli_latih.csv", delimiter=",")
xs = np.linspace(0, 1, 300)
fig, axs = plt.subplots(1, 3, figsize=(3.27, 1.45),
                        dpi=200, sharey=True)
for ax, der, jdl in zip(axs, [1, 3, 9],
                        ["derajat 1: underfit",
                         "derajat 3: pas",
                         "derajat 9: overfit"]):
    k = np.loadtxt(f"data/poli_koef{der}.csv")
    ax.plot(xs, np.sin(2 * np.pi * xs), ":",
            color=ABU, lw=1)
    ax.plot(xs, np.polyval(k, xs), color=MARUN, lw=1.1)
    ax.plot(d[:, 0], d[:, 1], "o", color=GELAP, ms=2)
    ax.set_title(jdl, fontsize=6.5)
    ax.set_ylim(-1.8, 1.8)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout(pad=.4)
fig.savefig("gambar/g4-01-polinomial.png")

# 2. skema 5-fold
fig, ax = plt.subplots(figsize=(3.27, 1.35), dpi=200)
for i in range(5):
    for j in range(5):
        c = MARUN if i == j else MMUDA
        ax.add_patch(plt.Rectangle((j, 4 - i), .94, .8,
                                   color=c))
    ax.text(-.15, 4 - i + .4, f"fold {i + 1}",
            ha="right", va="center", fontsize=6.5)
ax.text(5.1, 4.4, "■ validasi", color=MARUN,
        fontsize=6.5, va="center")
ax.text(5.1, 3.4, "■ latih", color="#C98C95",
        fontsize=6.5, va="center")
ax.set_xlim(-1.1, 6.6)
ax.set_ylim(-.1, 5)
ax.axis("off")
fig.tight_layout(pad=.2)
fig.savefig("gambar/g4-02-kfold.png")

# 3. kurva belajar tanpa regularisasi
r = json.load(open("data/riwayat.json"))
fig, axs = plt.subplots(1, 2, figsize=(3.27, 1.7),
                        dpi=200)
for ax, g, jdl in zip(axs, ["tanpa", "L2"],
                      ["tanpa regularisasi", "dengan L2"]):
    h = r[g]
    ax.plot(h["loss"], color=ABU, lw=1, label="latih")
    ax.plot(h["val_loss"], color=MARUN, lw=1,
            label="validasi")
    ax.set_title(jdl, fontsize=6.5)
    ax.set_ylim(0, 2.6)
    ax.set_xlabel("epoch", fontsize=6.5)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("loss")
axs[0].axvline(4, color=GELAP, lw=.5, ls=":")
axs[1].legend(frameon=False, loc="upper right")
fig.tight_layout(pad=.4)
fig.savefig("gambar/g4-03-kurva-belajar.png")

# 4. augmentasi
a = np.load("data/augmentasi.npy")
fig, axs = plt.subplots(1, 6, figsize=(3.27, .78),
                        dpi=200)
for i, ax in enumerate(axs):
    ax.imshow(a[i], cmap="Greys", vmin=0, vmax=1)
    ax.set_title("asli" if i == 0 else f"aug {i}",
                 fontsize=6.5, color=MARUN if i == 0
                 else GELAP)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout(pad=.2)
fig.savefig("gambar/g4-04-augmentasi.png")
