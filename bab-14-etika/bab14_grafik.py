"""Bab 14: grafik tingkat persetujuan dan TPR per
wilayah untuk setiap model."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
MARUN, ABU = "#7B1E2B", "#9A9AA0"
z = np.load("data/peluang.npz")
d, lunas = z["daerah"], z["lunas"]
tpr_k = (z["B"][~d & lunas] >= .5).mean()
ambang = np.quantile(z["B"][d & lunas], 1 - tpr_k)
model = {"A": z["A"] >= .5, "B": z["B"] >= .5,
         "C": z["C"] >= .5,
         "B+ambang": np.where(d, z["B"] >= ambang,
                              z["B"] >= .5)}
fig, axes = plt.subplots(1, 2, figsize=(3.6, 1.8),
                         sharey=True)
x = np.arange(len(model))
for ax, judul, syarat in [
        (axes[0], "tingkat persetujuan", True),
        (axes[1], "TPR (yang lunas)", lunas)]:
    kel = [("kota", ABU, ~d), ("daerah", MARUN, d)]
    for i, (lab, w, g) in enumerate(kel):
        nilai = [s[g & syarat].mean()
                 for s in model.values()]
        ax.bar(x + (i - .5) * .38, nilai, .38,
               color=w, label=lab)
    ax.set_xticks(x, model.keys(), rotation=25)
    ax.set_title(judul, fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, loc="upper right")
axes[0].set_ylim(0, 1)
fig.tight_layout(pad=.3)
fig.savefig("gambar/g14-01-keadilan.png", dpi=300,
            bbox_inches="tight", pad_inches=.03)
