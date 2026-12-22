"""Bab 5: ketahanan MLP dan CNN terhadap citra
uji yang digeser 1-2 piksel (tiga seed)."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from tensorflow import keras

L = keras.layers
LOSS = "sparse_categorical_crossentropy"
dg = load_digits()
X = (dg.images[..., None] / 16).astype("float32")
Xl, Xu, yl, yu = train_test_split(
    X, dg.target, test_size=0.2, stratify=dg.target,
    random_state=5)
geser = {"asli": Xu, "kanan 1": np.roll(Xu, 1, 2),
         "bawah 1": np.roll(Xu, 1, 1),
         "kanan 2": np.roll(Xu, 2, 2)}


def cnn(aug=False):
    return ([L.RandomTranslation(0.25, 0.25)]
            if aug else []) + [
        L.Conv2D(16, 3, padding="same",
                 activation="relu"), L.MaxPooling2D(),
        L.Conv2D(32, 3, padding="same",
                 activation="relu"), L.MaxPooling2D(),
        L.Flatten()]


model = {"MLP": lambda: [L.Flatten(),
                         L.Dense(64, "relu")],
         "CNN": cnn, "CNN+aug": lambda: cnn(True)}
kepala = "".join(f"{g:>9}" for g in geser)
print(f"{'model':<8}{kepala}")
for nama, isi in model.items():
    ak = []
    for seed in range(3):
        keras.utils.set_random_seed(seed)
        m = keras.Sequential([keras.Input((8, 8, 1)),
                              *isi(),
                              L.Dense(10, "softmax")])
        m.compile("adam", LOSS, metrics=["accuracy"])
        m.fit(Xl, yl, epochs=30, verbose=0)
        ak.append([m.evaluate(g, yu, verbose=0)[1]
                   for g in geser.values()])
    print(f"{nama:<8}" + "".join(
        f"{a:>9.3f}" for a in np.mean(ak, 0)))
