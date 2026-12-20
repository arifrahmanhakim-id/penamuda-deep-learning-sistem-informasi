"""Bab 5: lapisan augmentasi Keras pada satu citra
digit (aktif hanya saat pelatihan)."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from sklearn.datasets import load_digits
from tensorflow import keras

keras.utils.set_random_seed(3)
x = load_digits().images[3][None, ..., None] / 16
aug = keras.Sequential([
    keras.layers.RandomRotation(0.08),
    keras.layers.RandomTranslation(0.12, 0.12),
    keras.layers.RandomZoom(0.1)])
hasil = [aug(x, training=True)[0, ..., 0]
         for _ in range(5)]
print("piksel:", x.min(), "-", x.max())
print("inferensi tak berubah:",
      np.allclose(aug(x, training=False), x))
np.save("data/augmentasi.npy", [x[0, ..., 0], *hasil])
