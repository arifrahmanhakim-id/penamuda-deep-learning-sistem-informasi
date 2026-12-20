"""Bab 9: grafik galat rekonstruksi, GAN, VAE, dan
proses maju difusi."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"


def simpan(fig, nama):
    fig.tight_layout(pad=.3)
    fig.savefig(f"gambar/{nama}", bbox_inches="tight",
                pad_inches=.03, dpi=300)


def rapi(ax):
    ax.spines[["top", "right"]].set_visible(False)


# 1. galat rekonstruksi
d = np.load("data/galat.npz")
fig, ax = plt.subplots(figsize=(3.4, 1.8))
kotak = np.logspace(-2, 2, 40)
ax.hist(d["g"][d["y"] == 0], kotak, color=ABU,
        label="normal")
ax.hist(d["g"][d["y"] == 1], kotak, color=MARUN,
        label="penipuan")
ax.axvline(d["b"], color=GELAP, ls="--", lw=1)
ax.text(d["b"] * 1.1, 60, "batas", fontsize=7)
ax.set_xscale("log")
ax.set_xlabel("galat rekonstruksi (skala log)")
ax.set_ylabel("banyak transaksi")
ax.legend(frameon=False)
rapi(ax)
simpan(fig, "g9-01-galat.png")

# 2. GAN dan VAE: asli vs sintetis
df = pd.read_csv("data/transaksi.csv")
asli = df[df.penipuan == 0]
vae = pd.read_csv("data/sintetis.csv")
gan = torch.load("data/gan.pt").numpy().ravel()
fig, axs = plt.subplots(1, 2, figsize=(3.6, 1.6))
for ax, a, b, judul in [
        (axs[0], asli.nominal_log, gan, "GAN: nominal_log"),
        (axs[1], asli.jarak_km, vae.jarak_km,
         "VAE: jarak_km")]:
    k = np.linspace(min(a.min(), b.min()),
                    max(a.max(), b.max()), 30)
    ax.hist(a, k, color=ABU, label="asli", density=True)
    ax.hist(b, k, histtype="step", color=MARUN, lw=1.2,
            label="sintetis", density=True)
    ax.set_title(judul, fontsize=7.5)
    ax.set_yticks([])
    rapi(ax)
axs[0].legend(frameon=False, fontsize=6.5)
simpan(fig, "g9-02-sintetis.png")

# 3. proses maju difusi pada titik-titik berbentuk cincin
rng = np.random.default_rng(9)
sudut = rng.uniform(0, 2 * np.pi, 600)
x0 = np.c_[np.cos(sudut), np.sin(sudut)] * 1.5
abar = np.cumprod(1 - np.linspace(1e-4, .02, 1000))
fig, axs = plt.subplots(1, 4, figsize=(3.6, 1.1))
for ax, t in zip(axs, [0, 50, 200, 1000]):
    a = 1.0 if t == 0 else abar[t - 1]
    xt = np.sqrt(a) * x0 + np.sqrt(1 - a) \
        * rng.normal(size=x0.shape)
    ax.scatter(*xt.T, s=1, color=MARUN)
    ax.set(xlim=(-3.5, 3.5), ylim=(-3.5, 3.5),
           xticks=[], yticks=[], aspect="equal")
    ax.set_title(f"t = {t}", fontsize=7)
simpan(fig, "g9-03-difusi.png")
