"""Bab 2: perceptron belajar AND, gagal pada XOR,
dan jaringan 2-2-1 yang menyelesaikan XOR."""
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def tangga(z):
    return (z >= 0).astype(int)


def latih_perceptron(y, eta=0.5):
    w, b = np.zeros(2), 0.0
    for ep in range(1, 11):
        salah = 0
        for xi, ti in zip(X, y):
            galat = ti - tangga(w @ xi + b)
            w = w + eta * galat * xi
            b = b + eta * galat
            salah += galat != 0
        if ep <= 2 or salah == 0:
            print(f"  epoch {ep}: w={w}, b={b},",
                  f"salah={salah}")
        if salah == 0:
            return w, b
    return w, b


for nama, y in [("AND", [0, 0, 0, 1]),
                ("XOR", [0, 1, 1, 0])]:
    print("Perceptron belajar", nama)
    w, b = latih_perceptron(y)
    print("  tebakan:", tangga(X @ w + b),
          "target:", y)

# jaringan 2-2-1: h1 = OR, h2 = AND, y = h1 - h2
H = tangga(X @ [[1, 1], [1, 1]] + [-0.5, -1.5])
Y = tangga(H @ [1, -1] - 0.5)
print("Jaringan 2-2-1 untuk XOR:")
for xi, hi, yi in zip(X, H, Y):
    print(f"  x={xi} h={hi} y={yi}")
