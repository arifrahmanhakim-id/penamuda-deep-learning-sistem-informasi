"""Bab 5: kurva ROC dan AUC (contoh kecil dan kelas
angka 8 pada CNN digit)."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

print("AUC contoh kecil:", round(roc_auc_score(
    [1, 1, 0, 1, 0, 0], [.9, .7, .6, .4, .3, .1]), 4))

d = np.load("data/prediksi.npz")
asli, skor = d["y"] == 8, d["proba"][:, 8]
auc = roc_auc_score(asli, skor)
print("AUC angka 8:", round(auc, 4))
fpr, tpr, _ = roc_curve(asli, skor)
np.savez("data/roc8.npz", fpr=fpr, tpr=tpr)
