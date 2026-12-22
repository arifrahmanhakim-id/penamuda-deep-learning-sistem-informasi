"""Bab 4: pengaruh banyak data latih terhadap celah
generalisasi, dengan dan tanpa regularisasi."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from sklearn.datasets import make_moons
from tensorflow import keras
from tensorflow.keras import layers, regularizers

X, y = make_moons(3000, noise=0.35, random_state=2)
Xv, yv = X[2000:], y[2000:]       # validasi: 1.000


def model(gaya):
    reg = regularizers.l2(0.01) if gaya == "L2" \
        else None
    m = keras.Sequential([keras.Input((2,))])
    for _ in range(3):
        m.add(layers.Dense(64, "relu",
                           kernel_regularizer=reg))
        if gaya == "dropout":
            m.add(layers.Dropout(0.5))
    m.add(layers.Dense(1, "sigmoid"))
    m.compile(keras.optimizers.Adam(0.003),
              "binary_crossentropy",
              metrics=["accuracy"])
    return m


print("n latih  model     akurasi val   celah")
for n in [100, 300, 1000]:
    Xn, yn = X[:n], y[:n]
    for gaya in ["tanpa", "L2", "dropout"]:
        val, celah = [], []
        for seed in range(3):
            keras.utils.set_random_seed(seed)
            m = model(gaya)
            m.fit(Xn, yn, epochs=100,
                  batch_size=32, verbose=0)
            _, a_lat = m.evaluate(Xn, yn, verbose=0)
            _, a_val = m.evaluate(Xv, yv, verbose=0)
            val.append(a_val)
            celah.append(a_lat - a_val)
        mu, sb = np.mean(val), np.std(val)
        print(f"{n:>6}  {gaya:<8} {mu:>7.3f}",
              f"±{sb:.3f} {np.mean(celah):>7.3f}")
