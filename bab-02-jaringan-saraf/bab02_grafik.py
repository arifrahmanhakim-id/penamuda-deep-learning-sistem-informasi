"""Bab 2: grafik fungsi aktivasi dan diagram
jaringan Kasus 2."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"

z = np.linspace(-4, 4, 401)
fungsi = [("tangga (step)", (z >= 0).astype(float)),
          ("sigmoid", 1 / (1 + np.exp(-z))),
          ("tanh", np.tanh(z)),
          ("ReLU", np.maximum(0, z))]
fig, axs = plt.subplots(2, 2, figsize=(3.27, 2.7),
                        dpi=200, sharex=True)
for ax, (nama, f) in zip(axs.ravel(), fungsi):
    ax.axhline(0, color=ABU, lw=.5)
    ax.axvline(0, color=ABU, lw=.5)
    ax.plot(z, f, color=MARUN, lw=1.4)
    ax.set_title(nama, fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
for ax in axs[1]:
    ax.set_xlabel("z")
fig.tight_layout()
fig.savefig("gambar/g2-01-aktivasi.png")

# diagram jaringan 3-2-1 (Kasus 2)
fig, ax = plt.subplots(figsize=(3.27, 2.2), dpi=200)
lap = [[(0, .8), (0, .5), (0, .2)],
       [(1, .65), (1, .35)], [(2, .5)]]
nama = [["$x_1$", "$x_2$", "$x_3$"],
        ["$h_1$", "$h_2$"], [r"$\hat{y}$"]]
for a, b in [(0, 1), (1, 2)]:
    for p in lap[a]:
        for q in lap[b]:
            ax.plot([p[0], q[0]], [p[1], q[1]],
                    color=ABU, lw=.7, zorder=1)
for i, titik in enumerate(lap):
    for (x, y), t in zip(titik, nama[i]):
        ax.scatter(x, y, s=330, zorder=2,
                   color="white" if i == 0 else MARUN,
                   edgecolor=GELAP, lw=.8)
        ax.text(x, y, t, ha="center", va="center",
                zorder=3, fontsize=7.5,
                color=GELAP if i == 0 else "white")
for x, t in [(0, "masukan"), (1, "tersembunyi"),
             (2, "keluaran")]:
    ax.text(x, .02, t, ha="center", fontsize=7)
ax.set_xlim(-.4, 2.4)
ax.set_ylim(-.05, .95)
ax.axis("off")
fig.tight_layout()
fig.savefig("gambar/g2-02-jaringan.png")

# XOR: empat titik, dua garis dari neuron h1 (OR)
# dan h2 (AND) yang bersama-sama memisahkan kelas
fig, ax = plt.subplots(figsize=(2.6, 2.4), dpi=200)
for (x, y), t in zip([(0, 0), (0, 1), (1, 0), (1, 1)],
                     [0, 1, 1, 0]):
    ax.scatter(x, y, s=70, zorder=3,
               color=MARUN if t else "white",
               edgecolor=GELAP, lw=.8)
    ax.text(x + .06, y + .07, f"y={t}", fontsize=7)
g = np.linspace(-.3, 1.3, 2)
ax.plot(g, .5 - g, "--", color=ABU, lw=1)
ax.plot(g, 1.5 - g, "--", color=ABU, lw=1)
ax.text(.08, .27, "h1 (OR)", fontsize=6.5,
        rotation=-45, color=GELAP)
ax.text(.58, .78, "h2 (AND)", fontsize=6.5,
        rotation=-45, color=GELAP)
ax.set_xlim(-.3, 1.3)
ax.set_ylim(-.3, 1.3)
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_aspect("equal")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g2-06-xor.png")
