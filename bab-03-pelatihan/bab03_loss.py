"""Bab 3: tiga fungsi loss dihitung dengan NumPy
lalu dicocokkan dengan Keras."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from tensorflow import keras

A = np.array
# MSE: harga rumah (juta rupiah x 100)
y, y_hat = A([3.0, 5.0, 2.5]), A([2.5, 5.0, 3.0])
# BCE: tiga pelanggan, peluang churn
t, p = A([1.0, 1.0, 0.0]), A([0.9, 0.2, 0.3])
# CCE: satu keluhan, 3 kategori
t3, p3 = A([[0.0, 1.0, 0.0]]), A([[0.2, 0.7, 0.1]])

bce = -(t * np.log(p) + (1 - t) * np.log(1 - p))
print("BCE per data:", bce.round(4))
L = keras.losses
for nama, hitung, k in [
        ("MSE", np.mean((y - y_hat) ** 2),
         L.MeanSquaredError()(y, y_hat)),
        ("BCE", bce.mean(),
         L.BinaryCrossentropy()(t, p)),
        ("CCE", -np.sum(t3 * np.log(p3)),
         L.CategoricalCrossentropy()(t3, p3))]:
    print(nama, "NumPy", round(hitung, 4),
          "| Keras", round(float(k), 4))
