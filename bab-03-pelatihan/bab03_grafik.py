"""Bab 3: grafik gradient descent, laju belajar,
dan kurva loss pengoptimasi."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"
MMUDA = "#C98C95"

# 1. lintasan gradient descent eta = 0.1
w = np.linspace(-0.5, 6.5, 200)
jejak = np.loadtxt("data/jejak_eta0.1.csv")[:8]
fig, ax = plt.subplots(figsize=(3.27, 2.1), dpi=200)
ax.plot(w, (w - 3) ** 2, color=ABU, lw=1.2)
ax.plot(jejak, (jejak - 3) ** 2, "o-", color=MARUN,
        ms=3.5, lw=.8)
for i in range(4):
    ax.annotate(f"$w_{i}$", (jejak[i], (jejak[i] - 3)
                ** 2), textcoords="offset points",
                xytext=(4, 3), fontsize=7)
ax.set_xlabel("bobot w")
ax.set_ylabel("loss L(w) = (w - 3)²")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g3-01-gd.png")

# 2. pengaruh laju belajar (tiga panel)
fig, axs = plt.subplots(1, 3, figsize=(3.27, 1.6),
                        dpi=200, sharey=True)
for ax, eta, judul in zip(
        axs, [0.1, 0.9, 1.1],
        ["η = 0,1 (pelan)", "η = 0,9 (berayun)",
         "η = 1,1 (meledak)"]):
    j = np.loadtxt(f"data/jejak_eta{eta}.csv")[:9]
    ax.axhline(3, color=ABU, lw=.6)
    ax.plot(range(9), j, "o-", color=MARUN, ms=2.2,
            lw=.8)
    ax.set_title(judul, fontsize=6.5)
    ax.set_ylim(-4, 10)
    ax.set_xlabel("langkah", fontsize=6.5)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("nilai w")
fig.tight_layout()
fig.savefig("gambar/g3-02-laju-belajar.png")

# 3. kurva loss pengoptimasi
d = np.loadtxt("data/loss_optimizer.csv", delimiter=",",
               skiprows=1)
nama = open("data/loss_optimizer.csv").readline()
nama = nama.strip().split(",")
fig, ax = plt.subplots(figsize=(3.27, 2.1), dpi=200)
for i, (n, c, ls) in enumerate(zip(
        nama, [ABU, GELAP, MMUDA, MARUN],
        ["--", ":", "-.", "-"])):
    ax.plot(range(1, 41), d[:, i], ls, color=c,
            lw=1.2, label=n)
ax.set_xlabel("epoch")
ax.set_ylabel("loss latih (BCE)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g3-03-optimizer.png")

# 4. turunan sigmoid
z = np.linspace(-6, 6, 300)
s = 1 / (1 + np.exp(-z))
fig, ax = plt.subplots(figsize=(3.27, 1.7), dpi=200)
ax.plot(z, s, color=ABU, lw=1.2, label="σ(z)")
ax.plot(z, s * (1 - s), color=MARUN, lw=1.4,
        label="σ'(z) = σ(z)(1 - σ(z))")
ax.axhline(.25, color=GELAP, lw=.5, ls=":")
ax.text(3.2, .29, "maks 0,25", fontsize=7)
ax.set_xlabel("z")
ax.legend(frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g3-04-turunan-sigmoid.png")
