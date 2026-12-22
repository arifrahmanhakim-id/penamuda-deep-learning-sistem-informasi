"""Bab 11: kemiripan tugas sumber menentukan manfaat
transfer. Jarak-A proksi dan akurasi ekstraksi ciri
(5 contoh per kelas sasaran), 3 seed."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from tensorflow import keras

L = keras.layers
LOSS = "sparse_categorical_crossentropy"
A = dict(padding="same", activation="relu")
d = load_digits()
X, y = d.images[..., None] / 16, d.target
rng = np.random.default_rng(11)


def foto(G, k=1):        # sama dengan bab11_transfer
    G = np.repeat(G, k, axis=0)
    g = rng.integers(-1, 2, (len(G), 2))
    G = np.stack([np.roll(a, tuple(s), (0, 1))
                  for a, s in zip(G, g)])
    G = G + rng.normal(0, .3, G.shape)
    return np.clip(G, 0, 1)


Xs, ys = foto(X[y < 5], 10), np.repeat(y[y < 5], 10)
Xt, yt = foto(X[y >= 5]), y[y >= 5] - 5
acak = np.random.default_rng(0).permutation(ys)
sumber = {"tanpa (dari nol)": None,
          "angka 0-4": (Xs, ys),
          "angka 0-4 dibalik": (1 - Xs, ys),
          "label diacak": (Xs, acak)}


def jarak_a(S):             # 2(1 - 2 galat pembeda)
    Z = np.r_[S, Xt].reshape(-1, 64)
    lab = np.r_[np.zeros(len(S)), np.ones(len(Xt))]
    ak = cross_val_score(LogisticRegression(
        max_iter=2000), Z, lab, cv=5).mean()
    return 2 * (1 - 2 * (1 - ak))


def model(seed, n_kelas=5):
    keras.utils.set_random_seed(seed)
    m = keras.Sequential([
        keras.Input((8, 8, 1)), L.Conv2D(16, 3, **A),
        L.MaxPooling2D(), L.Conv2D(32, 3, **A),
        L.Flatten(), L.Dense(n_kelas, "softmax")])
    m.compile("adam", LOSS, metrics=["accuracy"])
    return m


print(f"{'sumber':<19}{'jarak-A':>8}{'akurasi':>14}")
for nama, data in sumber.items():
    ak = []
    for s in range(3):
        r = np.random.default_rng(s)
        idx = np.concatenate([r.choice(
            np.flatnonzero(yt == k), 5, False)
            for k in range(5)])
        uji = np.setdiff1d(np.arange(len(yt)), idx)
        m = model(s)
        if data:                    # latih sumber
            m.fit(*data, epochs=30, verbose=0)
            for ly in m.layers[:-1]:
                ly.trainable = False  # bekukan
            m.layers[-1].set_weights(model(s).layers[
                -1].get_weights())       # kepala baru
            m.compile(keras.optimizers.Adam(1e-2),
                      LOSS, metrics=["accuracy"])
        m.fit(Xt[idx], yt[idx], epochs=100,
              batch_size=8, verbose=0)
        ak.append(m.evaluate(Xt[uji], yt[uji],
                             verbose=0)[1])
    ja = f"{jarak_a(data[0]):.2f}" if data else "-"
    print(f"{nama:<19}{ja:>8}"
          f"{np.mean(ak):>8.3f}±{np.std(ak):.3f}")
