"""Bab 5: grafik citra digit, skema konvolusi, peta
fitur, kurva belajar, matriks kebingungan, ROC."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"
PETA = LinearSegmentedColormap.from_list(
    "marun", ["#FFFFFF", "#E9C9CE", MARUN])


def simpan(fig, nama):
    fig.tight_layout(pad=.3)
    fig.savefig(f"gambar/{nama}", bbox_inches="tight",
                pad_inches=.03)


# 1. contoh citra dan angka pikselnya
dg = load_digits()
fig, axs = plt.subplots(1, 2, figsize=(3.27, 1.75),
                        dpi=200)
axs[0].imshow(dg.images[0], cmap="Greys")
img = dg.images[0].astype(int)
axs[1].imshow(img, cmap=PETA)
for (i, j), v in np.ndenumerate(img):
    axs[1].text(j, i, v, ha="center", va="center",
                fontsize=5,
                color="white" if v > 8 else GELAP)
for ax, t in zip(axs, ["citra angka 0",
                       "matriks piksel 8x8"]):
    ax.set_title(t, fontsize=6.5)
    ax.set_xticks([])
    ax.set_yticks([])
simpan(fig, "g5-01-citra-matriks.png")

# 2. contoh 10 kelas
fig, axs = plt.subplots(1, 10, figsize=(3.27, .5),
                        dpi=200)
for k, ax in enumerate(axs):
    ax.imshow(dg.images[k], cmap="Greys")
    ax.set_title(k, fontsize=6.5)
    ax.axis("off")
simpan(fig, "g5-02-sepuluh-digit.png")

# 3. skema konvolusi: jendela 3x3 bergeser
X = np.array([[3, 1, 0, 2, 4, 1], [2, 0, 1, 3, 1, 0],
              [1, 2, 3, 0, 2, 2], [0, 1, 2, 4, 1, 3],
              [2, 3, 1, 0, 0, 1], [1, 0, 2, 1, 3, 2]])
K = np.array([[1, 0, -1]] * 3)
Z = np.lib.stride_tricks.sliding_window_view(
    X, (3, 3)).__mul__(K).sum(axis=(2, 3))
fig, axs = plt.subplots(1, 3, figsize=(3.27, 1.25),
                        dpi=200, width_ratios=[6, 3, 4])
for ax, M, t in zip(axs, [X, K, Z],
                    ["masukan X (6x6)", "kernel K (3x3)",
                     "peta fitur Z (4x4)"]):
    ax.imshow(np.zeros_like(M), cmap=PETA, vmin=0,
              vmax=1)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, v, ha="center", va="center",
                fontsize=6, color=GELAP)
    ax.set_xticks(np.arange(-.5, len(M)), [])
    ax.set_yticks(np.arange(-.5, len(M)), [])
    ax.grid(color=ABU, lw=.4)
    ax.tick_params(length=0)
    ax.set_title(t, fontsize=6.5)
axs[0].add_patch(plt.Rectangle((-.5, -.5), 3, 3,
                               fill=False, ec=MARUN,
                               lw=1.4))
axs[2].add_patch(plt.Rectangle((-.5, -.5), 1, 1,
                               fill=False, ec=MARUN,
                               lw=1.4))
simpan(fig, "g5-03-skema-konvolusi.png")

# 4. peta fitur lapisan konvolusi pertama
d = np.load("data/prediksi.npz")
fig, axs = plt.subplots(2, 9, figsize=(3.27, .9),
                        dpi=200)
axs[0, 0].imshow(d["citra"], cmap="Greys")
axs[0, 0].set_title("masukan", fontsize=5)
for k in range(16):
    ax = axs[(k + 1) // 9, (k + 1) % 9]
    ax.imshow(d["peta"][..., k], cmap=PETA)
for ax in axs.flat:
    ax.axis("off")
axs[1, 0].text(.5, .5, "16 peta\nfitur", ha="center",
               va="center", fontsize=5.5,
               transform=axs[1, 0].transAxes)
simpan(fig, "g5-04-peta-fitur.png")

# 5. kurva belajar MLP vs CNN
r = json.load(open("data/riwayat.json"))
fig, axs = plt.subplots(1, 2, figsize=(3.27, 1.6),
                        dpi=200, sharey=True)
for ax, n in zip(axs, ["mlp", "cnn"]):
    ax.plot(r[n]["loss"], color=ABU, lw=1,
            label="latih")
    ax.plot(r[n]["val_loss"], color=MARUN, lw=1,
            label="validasi")
    ax.set_title(n.upper(), fontsize=6.5)
    ax.set_xlabel("epoch", fontsize=6.5)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("loss")
axs[1].legend(frameon=False)
simpan(fig, "g5-05-kurva-mlp-cnn.png")

# 6. matriks kebingungan
cm = confusion_matrix(d["y"], d["proba"].argmax(1))
fig, ax = plt.subplots(figsize=(2.4, 2.2), dpi=200)
ax.imshow(cm, cmap=PETA)
for (i, j), v in np.ndenumerate(cm):
    if v:
        ax.text(j, i, v, ha="center", va="center",
                fontsize=5.5,
                color="white" if v > 20 else GELAP)
ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xlabel("prediksi")
ax.set_ylabel("label asli")
simpan(fig, "g5-06-matriks-kebingungan.png")

# 7. ROC angka 8 dan contoh kecil
roc = np.load("data/roc8.npz")
fig, axs = plt.subplots(1, 2, figsize=(3.27, 1.65),
                        dpi=200)
fx = [0, 0, 0, 1 / 3, 1 / 3, 2 / 3, 1]
tx = [0, 1 / 3, 2 / 3, 2 / 3, 1, 1, 1]
for ax, f, t, j in [(axs[0], fx, tx,
                     "contoh kecil (AUC 0,889)"),
                    (axs[1], roc["fpr"], roc["tpr"],
                     "angka 8 (AUC 0,9998)")]:
    ax.plot([0, 1], [0, 1], ":", color=ABU, lw=.8)
    ax.plot(f, t, color=MARUN, lw=1.1,
            drawstyle="steps-post" if ax is axs[0]
            else "default", marker="o", ms=2)
    ax.set_title(j, fontsize=6.5)
    ax.set_xlabel("FPR", fontsize=6.5)
    for set_t in [ax.set_xticks, ax.set_yticks]:
        set_t([0, .5, 1], ["0", "0,5", "1"])
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("TPR", fontsize=6.5)
simpan(fig, "g5-07-roc.png")

# 8. augmentasi
a = np.load("data/augmentasi.npy")
fig, axs = plt.subplots(1, 6, figsize=(3.27, .78),
                        dpi=200)
for i, ax in enumerate(axs):
    ax.imshow(a[i], cmap="Greys", vmin=0, vmax=1)
    ax.set_title("asli" if i == 0 else f"aug {i}",
                 fontsize=6.5,
                 color=MARUN if i == 0 else GELAP)
    ax.axis("off")
simpan(fig, "g5-08-augmentasi.png")
