"""Bab 4: augmentasi citra digit 8x8 (bawaan
scikit-learn) dengan lapisan Keras."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from sklearn.datasets import load_digits
from tensorflow import keras

L = keras.layers
keras.utils.set_random_seed(0)
digit = load_digits()
x = digit.images[digit.target == 3][:1, ..., None]
x = x / 16                         # (1, 8, 8, 1)
augmentasi = keras.Sequential([
    L.RandomRotation(0.08),
    L.RandomTranslation(0.12, 0.12),
    L.RandomZoom(0.1)])
hasil = [augmentasi(x, training=True)[0, ..., 0]
         for _ in range(5)]
np.save("data/augmentasi.npy", [x[0, ..., 0], *hasil])
print("bentuk asli :", x.shape)
print("baris ke-3 asli :", x[0, 2, :, 0].round(2))
print("baris ke-3 aug 1:", np.round(hasil[0][2], 2))
