"""Bab 10: perkiraan ukuran tiga rancangan model:
tabel (MLP), citra (CNN), dan teks (LSTM)."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from tensorflow import keras

L = keras.layers
A = dict(activation="relu")
rancangan = {
    "churn (MLP)": [keras.Input((20,)),
                    L.Dense(32, "relu"),
                    L.Dense(1, "sigmoid")],
    "foto produk (CNN)": [keras.Input((64, 64, 3)),
                          L.Conv2D(16, 3, **A),
                          L.MaxPooling2D(),
                          L.Conv2D(32, 3, **A),
                          L.GlobalAveragePooling2D(),
                          L.Dense(5, "softmax")],
    "keluhan (LSTM)": [keras.Input((50,)),
                       L.Embedding(5000, 32),
                       L.LSTM(32),
                       L.Dense(4, "softmax")],
}
for nama, lapisan in rancangan.items():
    n = keras.Sequential(lapisan).count_params()
    print(f"{nama:<18}{n:>8} parameter",
          f"{n * 4 / 1024:7.1f} KB")
