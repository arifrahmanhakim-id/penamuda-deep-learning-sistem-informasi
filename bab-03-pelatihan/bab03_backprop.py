"""Bab 3: backpropagation satu neuron (sigmoid +
BCE) dihitung tangan, lalu dicek dengan autograd."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
import torch

x = np.array([1.0, 2.0])
w = np.array([0.5, -0.3])
b, y, eta = 0.1, 1.0, 0.1

# maju
z = w @ x + b
p = 1 / (1 + np.exp(-z))
L = -(y * np.log(p) + (1 - y) * np.log(1 - p))
# mundur (aturan rantai)
dL_dp = -y / p + (1 - y) / (1 - p)
dp_dz = p * (1 - p)
dL_dz = dL_dp * dp_dz
dL_dw = dL_dz * x
dL_db = dL_dz
print(f"z={z:.4f} p={p:.4f} L={L:.4f}")
print(f"dL/dp={dL_dp:.4f} dp/dz={dp_dz:.4f}",
      f"dL/dz={dL_dz:.4f}")
print("dL/dw =", dL_dw, " dL/db =", dL_db)

# pembaruan satu langkah
w2 = w - eta * dL_dw
b2 = b - eta * dL_db
p2 = 1 / (1 + np.exp(-(w2 @ x + b2)))
print("w baru =", w2.round(4), " b baru =",
      round(b2, 4))
print(f"p baru={p2:.4f} L baru={-np.log(p2):.4f}")

# TensorFlow GradientTape
wt = tf.Variable([0.5, -0.3], dtype=tf.float64)
bt = tf.Variable(0.1, dtype=tf.float64)
with tf.GradientTape() as tape:
    zt = tf.tensordot(wt, x, 1) + bt
    Lt = -tf.math.log(tf.sigmoid(zt))
gw, gb = tape.gradient(Lt, [wt, bt])
print("TF     dL/dw =", gw.numpy(),
      " dL/db =", gb.numpy())

# PyTorch autograd
wp = torch.tensor([0.5, -0.3], dtype=torch.float64,
                  requires_grad=True)
bp = torch.tensor(0.1, dtype=torch.float64,
                  requires_grad=True)
xp = torch.tensor(x)
Lp = -torch.log(torch.sigmoid(wp @ xp + bp))
Lp.backward()
print("Torch  dL/dw =", wp.grad.numpy(),
      " dL/db =", bp.grad.item())
