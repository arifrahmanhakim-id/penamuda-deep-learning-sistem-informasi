"""Bab 4: hitungan kecil regularisasi: penalti
L2/L1, dropout terbalik, normalisasi batch, dan
early stopping."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf

w = np.array([0.5, -1.0, 2.0])
lam = 0.01
print("L2 penalti:", round(lam * np.sum(w ** 2), 4))
l1 = lam * np.sum(np.abs(w))
print("L1 penalti:", round(l1, 4))
# gradien penalti L2 dan pembaruan satu langkah
eta, g_data = 0.1, np.array([0.2, 0.0, -0.1])
g_total = g_data + 2 * lam * w
print("gradien total:", g_total.round(4))
print("w baru      :", (w - eta * g_total).round(4))

# dropout terbalik, p = 0,5
a = np.array([0.8, 0.2, 1.0, 0.4])
topeng = np.array([1, 0, 1, 0])
print("dropout:", (a * topeng / (1 - 0.5)).round(4))
tf.keras.utils.set_random_seed(0)
d = tf.keras.layers.Dropout(0.5, seed=1)
print("Keras latih  :", d(a, training=True).numpy())
print("Keras inferen:", d(a, training=False).numpy())

# normalisasi batch untuk satu neuron, 4 data
z = np.array([2.0, 4.0, 6.0, 8.0])
mu, var = z.mean(), z.var()
z_hat = (z - mu) / np.sqrt(var + 1e-3)
print(f"mu={mu} var={var} z_hat={z_hat.round(4)}")
bn = tf.keras.layers.BatchNormalization(epsilon=1e-3)
print("Keras BN:", bn(z.reshape(4, 1), training=True)
      .numpy().ravel().round(4))

# early stopping, patience = 3
val = [0.60, 0.48, 0.41, 0.39, 0.40, 0.38, 0.39,
       0.41, 0.42, 0.45]
terbaik, tunggu = np.inf, 0
for ep, v in enumerate(val, 1):
    if v < terbaik:
        terbaik, ep_baik, tunggu = v, ep, 0
    else:
        tunggu += 1
    print(f"epoch {ep:>2}: val_loss {v:.2f}",
          f"terbaik {terbaik:.2f} tunggu {tunggu}")
    if tunggu == 3:
        print("berhenti; bobot epoch", ep_baik,
              "dipakai")
        break
