"""Bab 10: garis dasar dulu: aturan sederhana,
regresi logistik, lalu MLP untuk deteksi penipuan."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score as f1
from sklearn.metrics import precision_score as pres
from sklearn.metrics import recall_score as rec
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

df = pd.read_csv("data/transaksi.csv")
X, y = df.drop(columns="penipuan"), df.penipuan
Xl, Xu, yl, yu = train_test_split(
    X, y, test_size=.3, stratify=y, random_state=10)
sk = StandardScaler().fit(Xl)
bobot = {0: 1, 1: (yl == 0).sum() / (yl == 1).sum()}

aturan = (Xu.jam < 6) & (Xu.umur_akun_th < 1)
logreg = LogisticRegression(class_weight=bobot)
logreg.fit(sk.transform(Xl), yl)
p_log = logreg.predict_proba(sk.transform(Xu))[:, 1]

keras.utils.set_random_seed(10)
L = keras.layers
mlp = keras.Sequential([keras.Input((6,)),
                        L.Dense(16, "relu"),
                        L.Dense(8, "relu"),
                        L.Dense(1, "sigmoid")])
mlp.compile(loss="binary_crossentropy",
            optimizer="adam")
mlp.fit(sk.transform(Xl), yl, epochs=50, verbose=0,
        class_weight=bobot)
p_mlp = mlp.predict(sk.transform(Xu), verbose=0)[:, 0]

print(f"uji {len(yu)} transaksi, {yu.sum()} penipuan")
print("model      param  presisi recall  F1")
for nama, pred, n in [
        ("aturan", aturan, 0),
        ("logistik", p_log > .5, 7),
        ("MLP", p_mlp > .5, mlp.count_params())]:
    print(f"{nama:<10}{n:>5}  {pres(yu, pred):.3f}",
          f"  {rec(yu, pred):.3f}",
          f" {f1(yu, pred):.3f}")
np.save("data/p_log.npy", p_log)
np.save("data/y_uji.npy", yu.values)
