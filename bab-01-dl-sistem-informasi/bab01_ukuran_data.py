"""Bab 1: model klasik vs jaringan saraf saat data
bertambah (data sintetis dua bulan sabit)."""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = make_moons(6000, noise=0.25, random_state=42)
X_lat, X_uji, y_lat, y_uji = train_test_split(
    X, y, test_size=1000, random_state=42)

hasil = []
print("n latih | logistik | jaringan")
for n in [50, 100, 200, 500, 1000, 2000, 5000]:
    Xn, yn = X_lat[:n], y_lat[:n]
    lr = LogisticRegression().fit(Xn, yn)
    nn = MLPClassifier((32, 32), max_iter=2000,
                       random_state=0).fit(Xn, yn)
    hasil.append([n, lr.score(X_uji, y_uji),
                  nn.score(X_uji, y_uji)])
    print(*hasil[-1], sep=" | ")
np.savetxt("data/ukuran_data.csv", hasil, "%g", ",",
           header="n,logistik,jaringan", comments="")
