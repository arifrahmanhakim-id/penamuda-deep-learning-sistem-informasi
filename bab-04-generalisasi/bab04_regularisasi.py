"""Bab 4: jaringan besar pada data kecil berderau,
lalu diberi L2, dropout, batch norm, dan early
stopping."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import json

import numpy as np
from sklearn.datasets import make_moons
from tensorflow import keras
from tensorflow.keras import layers, regularizers

X, y = make_moons(1100, noise=0.35, random_state=2)
X_lat, y_lat = X[:100], y[:100]   # latih: kecil
X_val, y_val = X[100:], y[100:]   # validasi: 1.000


def model(gaya):
    keras.utils.set_random_seed(5)
    reg = regularizers.l2(0.01) if gaya == "L2" \
        else None
    m = keras.Sequential([keras.Input((2,))])
    for _ in range(3):
        m.add(layers.Dense(128,
                           kernel_regularizer=reg))
        if gaya == "batch norm":
            m.add(layers.BatchNormalization())
        m.add(layers.Activation("relu"))
        if gaya == "dropout":
            m.add(layers.Dropout(0.5))
    m.add(layers.Dense(1, "sigmoid"))
    m.compile(optimizer=keras.optimizers.Adam(0.003),
              loss="binary_crossentropy",
              metrics=["accuracy"])
    return m


print("model          ep  | loss latih val",
      "| akurasi latih val")
riwayat = {}
for gaya in ["tanpa", "L2", "dropout", "batch norm",
             "early stopping"]:
    cb = [keras.callbacks.EarlyStopping(
        patience=20, restore_best_weights=True)
    ] if gaya == "early stopping" else []
    m = model(gaya)
    h = m.fit(X_lat, y_lat, epochs=300, batch_size=32,
              validation_data=(X_val, y_val),
              callbacks=cb, verbose=0).history
    riwayat[gaya] = {k: [round(v, 5) for v in h[k]]
                     for k in h}
    l_lat, a_lat = m.evaluate(X_lat, y_lat, verbose=0)
    l_val, a_val = m.evaluate(X_val, y_val, verbose=0)
    print(f"{gaya:<14} ep {len(h['loss']):>3} | loss",
          f"{l_lat:.3f} {l_val:.3f} | akurasi",
          f"{a_lat:.3f} {a_val:.3f}")
json.dump(riwayat, open("data/riwayat.json", "w"))
print("parameter jaringan:", model("tanpa")
      .count_params())
