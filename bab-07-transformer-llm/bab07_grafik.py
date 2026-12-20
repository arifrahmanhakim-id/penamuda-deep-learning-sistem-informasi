"""Bab 7: grafik bobot attention, loss GPT mini,
dan pengaruh suhu pada peluang kata."""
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
                pad_inches=.03, dpi=300)


# 1. bobot attention biasa dan causal
kata = ["barang", "tidak", "bagus"]
A = np.load("data/bobot.npy")
C = np.tril(np.exp(np.array([[1, 0, 1], [0, 1, 1],
                             [1, 1, 2]]) / np.sqrt(2)))
C = C / C.sum(1, keepdims=True)
fig, axs = plt.subplots(1, 2, figsize=(3.6, 1.8))
for ax, M, judul in zip(axs, [A, C],
                        ["biasa", "dengan causal mask"]):
    ax.imshow(M, cmap=PETA, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.2f}".replace(".", ","),
                    ha="center", va="center", fontsize=6.5,
                    color="white" if M[i, j] > .6 else GELAP)
    ax.set_xticks(range(3), kata, rotation=30)
    ax.set_yticks(range(3), kata)
    ax.set_title(judul, fontsize=7.5)
    ax.set_xlabel("kunci (K)")
axs[0].set_ylabel("kueri (Q)")
simpan(fig, "g7-01-attention.png")

# 2. loss GPT mini
r = json.load(open("data/loss.json"))
fig, ax = plt.subplots(figsize=(3.4, 1.7))
ax.plot(range(1, len(r) + 1), r, color=MARUN)
ax.set_xlabel("epoch")
ax.set_ylabel("loss (entropi silang)")
ax.spines[["top", "right"]].set_visible(False)
simpan(fig, "g7-02-loss.png")

# 3. suhu
logit = np.array([2.0, 1.0, 0.0])
fig, ax = plt.subplots(figsize=(3.4, 1.7))
lebar = .26
for n, (T, w) in enumerate(zip([.5, 1, 2],
                               [MARUN, ABU, GELAP])):
    p = np.exp(logit / T) / np.exp(logit / T).sum()
    ax.bar(np.arange(3) + (n - 1) * lebar, p, lebar,
           color=w, label=f"T = {T}".replace(".", ","))
ax.set_xticks(range(3), ["cepat", "rapi", "lambat"])
ax.set_ylabel("peluang")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
simpan(fig, "g7-03-suhu.png")
