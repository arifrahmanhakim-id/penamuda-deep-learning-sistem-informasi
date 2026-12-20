"""Bab 4: pembagian latih/validasi/uji dan validasi
silang 5-fold dengan Keras."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import (KFold,
                                     train_test_split)
from tensorflow import keras

X, y = make_moons(n_samples=500, noise=0.3,
                  random_state=7)
X_sisa, X_uji, y_sisa, y_uji = train_test_split(
    X, y, test_size=0.2, random_state=7)
X_lat, X_val, y_lat, y_val = train_test_split(
    X_sisa, y_sisa, test_size=0.25, random_state=7)
print("latih", len(X_lat), "| validasi", len(X_val),
      "| uji", len(X_uji))


def model_baru():
    keras.utils.set_random_seed(4)
    m = keras.Sequential([
        keras.Input(shape=(2,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer=keras.optimizers.Adam(0.01),
              loss="binary_crossentropy",
              metrics=["accuracy"])
    return m


skor = []
kf = KFold(n_splits=5, shuffle=True, random_state=7)
for i, (a, b) in enumerate(kf.split(X_sisa), 1):
    m = model_baru()
    m.fit(X_sisa[a], y_sisa[a], epochs=60,
          batch_size=32, verbose=0)
    _, akurasi = m.evaluate(X_sisa[b], y_sisa[b],
                            verbose=0)
    skor.append(akurasi)
    print(f"fold {i}: latih {len(a)}, validasi",
          f"{len(b)}, akurasi {akurasi:.3f}")
skor = np.array(skor)
print(f"rata-rata {skor.mean():.3f},",
      f"simpangan baku {skor.std():.3f}")
