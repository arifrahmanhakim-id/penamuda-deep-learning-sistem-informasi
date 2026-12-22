"""Bab 3: kepekaan tiga pengoptimasi terhadap laju
belajar (data dua bulan sabit, tiga seed)."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from sklearn.datasets import make_moons
from tensorflow import keras

X, y = make_moons(1000, noise=0.2, random_state=0)
opsi = {"SGD": lambda e: keras.optimizers.SGD(e),
        "Momentum": lambda e: keras.optimizers.SGD(
            e, momentum=0.9),
        "Adam": lambda e: keras.optimizers.Adam(e)}
laju = [0.001, 0.01, 0.1, 1.0]
print("loss akhir (40 epoch)" + "".join(
    f"{e:>11}" for e in laju))
for nama, buat in opsi.items():
    baris = f"{nama:<21}"
    for e in laju:
        L = []
        for seed in range(3):
            keras.utils.set_random_seed(seed)
            m = keras.Sequential([
                keras.Input((2,)),
                keras.layers.Dense(16, "relu"),
                keras.layers.Dense(16, "relu"),
                keras.layers.Dense(1, "sigmoid")])
            m.compile(buat(e), "binary_crossentropy")
            h = m.fit(X, y, epochs=40, batch_size=32,
                      verbose=0)
            L.append(h.history["loss"][-1])
        mu, sb = np.mean(L), np.std(L)
        baris += f"{mu:>6.3f}±{sb:.2f}"
    print(baris)
