"""Bab 6: satu sel RNN, LSTM, dan GRU (satu unit)
dihitung dengan NumPy lalu dicocokkan dengan Keras."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from tensorflow import keras


def sig(z):
    return 1 / (1 + np.exp(-z))


def keras_sel(sel, bobot, x, awal):
    sel.build((1, len(x), 1))
    sel.set_weights([np.array(b, "float32")
                     for b in bobot])
    y = sel(np.reshape(x, (1, -1, 1)),
            initial_state=awal)
    return np.round(y, 4).ravel()


# RNN: h_t = tanh(w_x x_t + w_h h_(t-1)), tiga langkah
wx, wh, h = 0.5, 0.8, 0.0
for t, xt in enumerate([1.0, 0.5, -1.0], 1):
    h = np.tanh(wx * xt + wh * h)
    print(f"RNN h{t} = {h:.4f}")
print("Keras:", keras_sel(
    keras.layers.SimpleRNN(1, return_sequences=True),
    [[[wx]], [[wh]], [0]], [1.0, 0.5, -1.0], None))

# LSTM satu langkah: x = 1, h0 = 0,2, c0 = 0,5
w = {"i": 0.6, "f": 0.5, "c": 0.9, "o": 0.7}
u = {"i": 0.3, "f": 0.4, "c": 0.2, "o": 0.1}
h0, c0 = 0.2, 0.5
z = {g: w[g] * 1.0 + u[g] * h0 for g in w}
i, f, o = sig(z["i"]), sig(z["f"]), sig(z["o"])
c_calon = np.tanh(z["c"])
c1 = f * c0 + i * c_calon
print(f"LSTM i={i:.4f} f={f:.4f} o={o:.4f}",
      f"c~={c_calon:.4f}")
print(f"     c1={c1:.4f} h1={o * np.tanh(c1):.4f}")
bobot = [[list(w.values())], [list(u.values())],
         [0] * 4]  # urutan Keras: i f c o
awal = [np.full((1, 1), h0), np.full((1, 1), c0)]
print("Keras:", keras_sel(keras.layers.LSTM(1), bobot,
                          [1.0], awal))

# GRU satu langkah: x = 1, h0 = 0,2
wz, uz, wr, ur, wn, un = 0.4, 0.3, 0.5, 0.6, 0.9, 0.7
zg = sig(wz + uz * h0)
r = sig(wr + ur * h0)
n = np.tanh(wn + un * (r * h0))
print(f"GRU z={zg:.4f} r={r:.4f} h~={n:.4f}",
      f"h1={zg * h0 + (1 - zg) * n:.4f}")
print("Keras:", keras_sel(
    keras.layers.GRU(1, reset_after=False),
    [[[wz, wr, wn]], [[uz, ur, un]], [0] * 3],
    [1.0], np.full((1, 1), h0)))
