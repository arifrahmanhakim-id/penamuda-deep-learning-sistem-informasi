"""Bab 2: forward propagation dengan NumPy untuk
tiga jaringan (contoh pelanggan membeli ulang)."""
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


x = np.array([0.6, 0.5, 0.9])  # kunjungan, belanja,
#                                kepuasan (sudah 0-1)
# Kasus 1: satu neuron
z = np.array([0.4, 0.3, 0.5]) @ x - 0.8
print("Kasus 1: z =", z.round(4),
      "y =", sigmoid(z).round(4))

# Kasus 2: satu lapisan tersembunyi (2 neuron)
W1 = np.array([[0.5, -0.2, 0.3],
               [-0.3, 0.6, 0.4]])
z1 = W1 @ x + [0.1, -0.2]
a1 = sigmoid(z1)
z = np.array([0.8, -0.5]) @ a1 + 0.1
print("Kasus 2: z1 =", z1.round(4),
      "a1 =", a1.round(4))
print("  z_out =", z.round(4),
      "y =", sigmoid(z).round(4))

# Kasus 3: dua lapisan tersembunyi (2 + 2)
W2 = np.array([[0.6, -0.4], [0.2, 0.7]])
z2 = W2 @ a1 + [0.0, -0.1]
a2 = sigmoid(z2)
z = np.array([0.9, -0.6]) @ a2 + 0.05
print("Kasus 3: z2 =", z2.round(4),
      "a2 =", a2.round(4))
print("  z_out =", z.round(4),
      "y =", sigmoid(z).round(4))

# fungsi aktivasi pada z = -2, 0, 2
zs = np.array([-2.0, 0.0, 2.0])
print("sigmoid:", sigmoid(zs).round(4))
print("tanh   :", np.tanh(zs).round(4))
print("ReLU   :", np.maximum(0, zs))

# softmax untuk tiga skor kelas
e = np.exp([2.0, 1.0, 0.1])
print("exp    :", e.round(4),
      "jumlah", e.sum().round(4))
print("softmax:", (e / e.sum()).round(4))
