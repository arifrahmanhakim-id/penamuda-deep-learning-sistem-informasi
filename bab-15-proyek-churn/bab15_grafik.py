"""Bab 15: manfaat bersih menurut persentase
pelanggan yang dihubungi, model vs acak."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bab15_dampak import manfaat

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
df = pd.read_csv("data/uji_peluang.csv")
rng = np.random.default_rng(15)
acak = df.assign(peluang=rng.random(len(df)))
x = np.arange(1, 101)
fig, ax = plt.subplots(figsize=(3.4, 1.8))
for d, w, lab in [(df, "#7B1E2B", "urut skor model"),
                  (acak, "#9A9AA0", "acak")]:
    ax.plot(x, [manfaat(d, p)[2] / 1e6 for p in x],
            color=w, label=lab)
ax.axhline(0, color="#2F2F33", lw=.5)
ax.axvline(20, color="#7B1E2B", lw=.5, ls=":")
ax.set_xlabel("pelanggan dihubungi (%)")
ax.set_ylabel("manfaat bersih (juta Rp)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=.3)
fig.savefig("gambar/g15-01-manfaat.png", dpi=300,
            bbox_inches="tight", pad_inches=.03)
