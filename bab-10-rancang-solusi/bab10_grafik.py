"""Bab 10: grafik manfaat bersih menurut ambang."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7})
MARUN, GELAP = "#7B1E2B", "#2F2F33"
p, y = np.load("data/p_log.npy"), np.load("data/y_uji.npy")
t = np.linspace(0.01, 0.999, 300)
tp = np.array([((p > a) & (y == 1)).sum() for a in t])
fp = np.array([((p > a) & (y == 0)).sum() for a in t])
bersih = (tp * 2_000_000 - (tp + fp) * 50_000) / 1e6
fig, ax = plt.subplots(figsize=(3.4, 1.7))
ax.plot(t, bersih, color=MARUN)
ax.set_xlabel("ambang peluang penipuan")
ax.set_ylabel("manfaat bersih\n(juta rupiah)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=.3)
fig.savefig("gambar/g10-01-ambang.png", dpi=300,
            bbox_inches="tight", pad_inches=.03)
