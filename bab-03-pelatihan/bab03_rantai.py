"""Bab 3: aturan rantai melewati lapisan tersembunyi
(jaringan 1-1-1, MSE), langkah adam pertama, dan
gradien yang menghilang."""
import numpy as np


def sig(z):
    return 1 / (1 + np.exp(-z))


x, y = 1.0, 1.0
w1, w2 = 0.8, 0.5
z1 = w1 * x
h = sig(z1)
y_hat = w2 * h            # keluaran linear
L = 0.5 * (y_hat - y) ** 2
dL_dyhat = y_hat - y
dL_dw2 = dL_dyhat * h
dL_dh = dL_dyhat * w2
dh_dz1 = h * (1 - h)
dL_dz1 = dL_dh * dh_dz1
dL_dw1 = dL_dz1 * x
print(f"h={h:.4f} y_hat={y_hat:.4f} L={L:.4f}")
print(f"dL/dy_hat={dL_dyhat:.4f}",
      f"dL/dw2={dL_dw2:.4f}")
print(f"dL/dh={dL_dh:.4f} dh/dz1={dh_dz1:.4f}")
print(f"dL/dz1={dL_dz1:.4f} dL/dw1={dL_dw1:.4f}")

# langkah pertama Adam untuk gradien g = -0.5
g, eta = -0.5, 0.001
b1, b2, eps = 0.9, 0.999, 1e-7
m = (1 - b1) * g
v = (1 - b2) * g ** 2
m_hat = m / (1 - b1)
v_hat = v / (1 - b2)
langkah = eta * m_hat / (np.sqrt(v_hat) + eps)
print(f"Adam: m={m:.4f} v={v:.6f}",
      f"m_hat={m_hat:.4f} v_hat={v_hat:.4f}")
print(f"      langkah = {langkah:.6f}")

# gradien menghilang: turunan sigmoid maks 0,25
for n in [1, 5, 10, 20]:
    print(f"{n:>2} lapisan sigmoid: 0.25^{n} =",
          f"{0.25 ** n:.2e}")
