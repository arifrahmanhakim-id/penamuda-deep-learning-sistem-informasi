"""Bab 5: MLP vs CNN pada 1.797 citra digit 8x8
bawaan scikit-learn, dengan Keras."""
import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from tensorflow import keras

L = keras.layers
keras.utils.set_random_seed(5)
dg = load_digits()
X = (dg.images[..., None] / 16).astype("float32")
y = dg.target
X_lat, X_uji, y_lat, y_uji = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=5)
print("latih", len(X_lat), "| uji", len(X_uji))

lapisan = {
    "mlp": [L.Flatten(), L.Dense(64, "relu")],
    "cnn": [L.Conv2D(16, 3, padding="same",
                     activation="relu"),
            L.MaxPooling2D(),
            L.Conv2D(32, 3, padding="same",
                     activation="relu"),
            L.MaxPooling2D(), L.Flatten()]}
riwayat = {}
for nama, isi in lapisan.items():
    m = keras.Sequential(
        [keras.Input((8, 8, 1)), *isi,
         L.Dense(10, "softmax")])
    m.compile(loss="sparse_categorical_crossentropy",
              optimizer="adam", metrics=["accuracy"])
    h = m.fit(X_lat, y_lat, epochs=30, verbose=0,
              validation_split=0.2)
    riwayat[nama] = h.history
    _, akurasi = m.evaluate(X_uji, y_uji, verbose=0)
    print(nama, "parameter", m.count_params(),
          "| akurasi uji", round(akurasi, 3))
for ly in m.layers:
    print(f"{ly.name:<16}{ly.output.shape}",
          ly.count_params())
proba = m.predict(X_uji, verbose=0)
peta = m.layers[0](X_uji[:1])  # 16 peta fitur
np.savez("data/prediksi.npz", y=y_uji, proba=proba,
         citra=X_uji[0, ..., 0], peta=peta[0])
json.dump(riwayat, open("data/riwayat.json", "w"))
