"""Bab 12: grafik banyak langkah per episode dan
kebijakan robot di dunia grid."""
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


def simpan(fig, nama):
    fig.tight_layout(pad=.3)
    fig.savefig(f"gambar/{nama}", dpi=300,
                bbox_inches="tight", pad_inches=.03)


fig, ax = plt.subplots(figsize=(3.4, 1.7))
for h, w, lab in [(0, ABU, "hukuman 0"),
                  (1, MARUN, "hukuman -1 per langkah")]:
    p = json.load(open(f"data/langkah_{h}.json"))
    ax.plot(np.convolve(p, np.ones(10) / 10, "valid"),
            color=w, label=lab)
ax.set_xlabel("episode")
ax.set_ylabel("langkah per episode\n(rerata 10 episode)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
simpan(fig, "g12-01-langkah.png")

Q = np.load("data/Q.npy")
fig, ax = plt.subplots(figsize=(1.9, 1.9))
arah = {0: (0, .3), 1: (0, -.3), 2: (-.3, 0), 3: (.3, 0)}
for s in range(16):
    b, k = divmod(s, 4)
    x, y = k, 3 - b
    if s in {5, 7, 11}:
        ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1,
                                   color=ABU))
    elif s == 15:
        ax.text(x, y, "rak", ha="center", va="center",
                color=MARUN, fontweight="bold")
    else:
        dx, dy = arah[int(np.argmax(Q[s]))]
        ax.arrow(x - dx / 2, y - dy / 2, dx, dy,
                 head_width=.15, color=GELAP)
ax.text(0, 3.35, "mulai", ha="center", fontsize=6.5)
ax.set(xlim=(-.5, 3.5), ylim=(-.5, 3.5), xticks=[],
       yticks=[], aspect="equal")
for v in np.arange(-.5, 4):
    ax.axhline(v, color=ABU, lw=.5)
    ax.axvline(v, color=ABU, lw=.5)
simpan(fig, "g12-02-kebijakan.png")
