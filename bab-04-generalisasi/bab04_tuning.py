"""Bab 4: penyetelan hiperparameter dengan pencarian
grid kecil, dinilai pada data validasi."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from itertools import product

from sklearn.datasets import make_moons
from tensorflow import keras

X, y = make_moons(1300, noise=0.35, random_state=2)
X_lat, y_lat = X[:200], y[:200]
X_val, y_val = X[200:700], y[200:700]
X_uji, y_uji = X[700:], y[700:]


def latih(neuron, laju):
    keras.utils.set_random_seed(5)
    m = keras.Sequential([
        keras.Input((2,)),
        keras.layers.Dense(neuron, "relu"),
        keras.layers.Dense(neuron, "relu"),
        keras.layers.Dense(1, "sigmoid")])
    m.compile(optimizer=keras.optimizers.Adam(laju),
              loss="binary_crossentropy",
              metrics=["accuracy"])
    m.fit(X_lat, y_lat, epochs=100, batch_size=32,
          verbose=0)
    return m


terbaik = (0,)
for neuron, laju in product([4, 16, 64],
                            [0.001, 0.01, 0.1]):
    m = latih(neuron, laju)
    _, a = m.evaluate(X_val, y_val, verbose=0)
    print(f"neuron {neuron:>2} laju {laju:<5}",
          f"akurasi validasi {a:.3f}")
    if a > terbaik[0]:
        terbaik = (a, (neuron, laju), m)
a, pilihan, m = terbaik
_, a_uji = m.evaluate(X_uji, y_uji, verbose=0)
print("terpilih:", pilihan, f"validasi {a:.3f}",
      f"uji {a_uji:.3f}")
