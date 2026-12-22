"""Bab 1: tiga model pada tiga jenis data,
lima pembagian acak (rata-rata ± simpangan baku)."""
import numpy as np
from sklearn.datasets import (load_digits, make_moons,
                              make_classification)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import ShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = {
    "tabel linear": make_classification(
        600, 10, n_informative=5, random_state=0),
    "bulan sabit": make_moons(600, noise=0.25,
                              random_state=0),
    "citra digit": load_digits(return_X_y=True),
}
model = {
    "logistik": LogisticRegression(max_iter=2000),
    "hutan acak": RandomForestClassifier(
        200, random_state=0),
    "jaringan": MLPClassifier((64, 64), max_iter=2000,
                              random_state=0),
}
bagi = ShuffleSplit(5, test_size=0.3, random_state=0)
kepala = "".join(f"{m:>14}" for m in model)
print(f"{'data':<13}{kepala}")
for nd, (X, y) in data.items():
    baris = f"{nd:<13}"
    for m in model.values():
        s = cross_val_score(make_pipeline(
            StandardScaler(), m), X, y, cv=bagi)
        baris += f"{s.mean():>8.3f} ±{s.std():.3f}"
    print(baris)
