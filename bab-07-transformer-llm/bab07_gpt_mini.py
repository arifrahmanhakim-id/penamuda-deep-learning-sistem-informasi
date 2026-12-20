"""Bab 7: GPT mini: satu blok Transformer decoder
yang belajar memprediksi kata berikutnya."""
import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
from tensorflow import keras

L = keras.layers
keras.utils.set_random_seed(7)
ulasan = pd.read_csv("data/ulasan.csv").ulasan
teks = [f"<awal> {u} <akhir>".split() for u in ulasan]
kosa = ["<pad>", *sorted(set(sum(teks, [])))]
idx = {k: i for i, k in enumerate(kosa)}
N, V, D = 11, len(kosa), 32  # panjang, kosakata, dim
data = np.array([[idx[k] for k in t]
                 + [0] * (N + 1 - len(t))
                 for t in teks])
X, Y = data[:, :-1], data[:, 1:]  # geser satu kata

# pengodean posisi sinusoidal (tanpa parameter)
sudut = np.arange(N)[:, None] / 10000 ** (
    np.arange(0, D, 2) / D)
PE = np.zeros((N, D), "float32")
PE[:, ::2], PE[:, 1::2] = np.sin(sudut), np.cos(sudut)

masuk = keras.Input((N,))
h = L.Embedding(V, D)(masuk) + PE
a = L.MultiHeadAttention(2, D // 2)(
    h, h, use_causal_mask=True)
h = L.LayerNormalization()(h + a)
f = L.Dense(D)(L.Dense(D, "relu")(h))
h = L.LayerNormalization()(h + f)
model = keras.Model(masuk, L.Dense(V, "softmax")(h))
model.compile(loss="sparse_categorical_crossentropy",
              optimizer="adam")
print("kosakata", V, "| parameter",
      model.count_params())
r = model.fit(X, Y, epochs=30, batch_size=32,
              verbose=0).history["loss"]
print(f"loss epoch 1 {r[0]:.3f},",
      f"epoch 30 {r[-1]:.3f}")
json.dump(r, open("data/loss.json", "w"))


def lanjut(awal):
    ids = [idx[k] for k in ["<awal>", *awal.split()]]
    x = np.array([ids + [0] * (N - len(ids))])
    p = model.predict(x, verbose=0)
    return p[0, len(ids) - 1]  # peluang kata berikut


p = lanjut("barangnya tidak")
for i in p.argsort()[::-1][:4]:
    print(f"  ... tidak {kosa[i]:<13}{p[i]:.3f}")
for kalimat in ["pengirimannya", "warnanya sangat"]:
    while len(kalimat.split()) < N - 1:
        k = kosa[lanjut(kalimat).argmax()]
        if k == "<akhir>":
            break
        kalimat += " " + k
    print("lanjutan:", kalimat)
