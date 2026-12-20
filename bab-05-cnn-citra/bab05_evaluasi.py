"""Bab 5: presisi, recall, dan F1 per kelas untuk
CNN digit."""
import numpy as np
from sklearn.metrics import (classification_report,
                             confusion_matrix)

d = np.load("data/prediksi.npz")
y, pred = d["y"], d["proba"].argmax(axis=1)
print(classification_report(y, pred, digits=3))
# angka 8 lawan bukan 8: [[TN FP] [FN TP]]
print(confusion_matrix(y == 8, pred == 8))
