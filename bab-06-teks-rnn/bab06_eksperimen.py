"""Bab 6: RNN, LSTM, dan GRU pada tugas ketergantungan
jarak jauh (label = kata pertama barisan)."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from tensorflow import keras

L = keras.layers
N = keras.initializers.RandomNormal
sel = {"RNN": L.SimpleRNN,
       "RNN-kecil": lambda n: L.SimpleRNN(
           n, recurrent_initializer=N(stddev=0.05)),
       "LSTM": L.LSTM, "GRU": L.GRU}
print("panjang" + "".join(f"{s:>11}" for s in sel))
for T in [10, 30, 60]:
    rng = np.random.default_rng(T)
    X = rng.integers(0, 20, (2400, T))   # kata acak
    y = rng.integers(0, 2, 2400)
    X[:, 0] = y                          # 0 atau 1
    baris = f"{T:>7}"
    for Sel in sel.values():
        ak = []
        for seed in range(3):
            keras.utils.set_random_seed(seed)
            m = keras.Sequential([
                keras.Input((T,)), L.Embedding(20, 8),
                Sel(16), L.Dense(1, "sigmoid")])
            m.compile("adam", "binary_crossentropy",
                      metrics=["accuracy"])
            m.fit(X[:2000], y[:2000], epochs=15,
                  batch_size=64, verbose=0)
            _, a = m.evaluate(X[2000:], y[2000:],
                              verbose=0)
            ak.append(a)
        mu, sb = np.mean(ak), np.std(ak)
        baris += f"{mu:>6.3f}±{sb:.2f}"
    print(baris)
