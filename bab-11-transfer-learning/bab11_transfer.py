"""Bab 11: transfer learning. Badan CNN dilatih pada
foto angka 0-4 (sumber, banyak data), lalu dipakai
untuk angka 5-9 (sasaran, 5 contoh per kelas)."""
import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from sklearn.datasets import load_digits
from tensorflow import keras

L = keras.layers
A = dict(padding="same", activation="relu")
d = load_digits()
X, y = d.images[..., None] / 16, d.target
rng = np.random.default_rng(11)


def foto(G, k=1):           # geser 1 piksel + derau
    G = np.repeat(G, k, axis=0)
    g = rng.integers(-1, 2, (len(G), 2))
    G = np.stack([np.roll(a, tuple(s), (0, 1))
                  for a, s in zip(G, g)])
    G = G + rng.normal(0, .3, G.shape)
    return np.clip(G, 0, 1)


Xs, ys = foto(X[y < 5], 10), np.repeat(y[y < 5], 10)
Xt, yt = foto(X[y >= 5]), y[y >= 5] - 5
N = int(os.environ.get("N", 5))   # contoh per kelas
r = np.random.default_rng(11)
idx = np.concatenate([
    r.choice(np.flatnonzero(yt == k), N, False)
    for k in range(5)])                # contoh latih
uji = np.setdiff1d(np.arange(len(yt)), idx)


def badan():                # pengekstrak ciri
    return keras.Sequential([
        keras.Input((8, 8, 1)), L.Conv2D(16, 3, **A),
        L.MaxPooling2D(), L.Conv2D(32, 3, **A),
        L.Flatten()])


def latih(m, X, y, lr, epoch, batch=8):
    m.compile(optimizer=keras.optimizers.Adam(lr),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
    m.fit(X, y, epochs=epoch, batch_size=batch,
          verbose=0)
    return m.evaluate(Xt[uji], yt[uji], verbose=0)[1]


hasil = {}


def lapor(nama, m, akurasi):
    n = sum(int(np.prod(w.shape))
            for w in m.trainable_weights)
    t = m.count_params()
    print(f"{nama:<15}dilatih {n:4d}/{t}",
          f"akurasi {akurasi:.3f}")
    hasil[nama] = akurasi


keras.utils.set_random_seed(11)   # 1. tugas sumber
b = badan()
m = keras.Sequential([b, L.Dense(5, "softmax")])
latih(m, Xs, ys, 1e-3, 30, 32)
w_sumber = b.get_weights()        # simpan bobot badan
print(f"sumber: {len(ys)} foto | sasaran: {N}",
      f"contoh/kelas, uji {len(uji)} foto")

keras.utils.set_random_seed(11)   # 2. dari nol
m = keras.Sequential([badan(), L.Dense(5, "softmax")])
lapor("dari nol", m,
      latih(m, Xt[idx], yt[idx], 1e-3, 100))

keras.utils.set_random_seed(11)   # 3. ekstraksi ciri
b = badan()
b.set_weights(w_sumber)
b.trainable = False               # bekukan badan
m = keras.Sequential([b, L.Dense(5, "softmax")])
lapor("ekstraksi ciri", m,
      latih(m, Xt[idx], yt[idx], 1e-2, 100))

b.trainable = True                # 4. fine-tuning
lapor("fine-tuning", m,
      latih(m, Xt[idx], yt[idx], 1e-4, 50))
json.dump(hasil, open(f"data/hasil_{N}.json", "w"))
