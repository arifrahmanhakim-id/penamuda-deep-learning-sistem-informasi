"""Bab 3: gradient descent pada L(w) = (w - 3)^2
dengan beberapa laju belajar."""
import numpy as np


def loss(w):
    return (w - 3) ** 2


def gradien(w):
    return 2 * (w - 3)


# gradien numerik untuk memeriksa turunan di w = 0
h = 1e-4
num = (loss(h) - loss(-h)) / (2 * h)
print(f"Gradien di w=0: rumus {gradien(0):.4f},",
      f"numerik {num:.4f}")

for eta in [0.1, 0.5, 0.9, 1.1]:
    jejak = [0.0]
    for _ in range(20):
        w = jejak[-1]
        jejak.append(w - eta * gradien(w))
    print(f"eta={eta}: w1..w3 =",
          np.round(jejak[1:4], 4),
          f"w20 = {jejak[-1]:.4f}")
    np.savetxt(f"data/jejak_eta{eta}.csv", jejak,
               fmt="%.6f")

# momentum (beta 0.9) dan RMSprop (rho 0.9), eta 0.1
w = v = 0.0
for k in (1, 2):
    g = gradien(w)
    v = 0.9 * v - 0.1 * g
    w = w + v
    print(f"momentum langkah {k}: g={g:.4f}",
          f"v={v:.4f} w={w:.4f}")
w = s = 0.0
for k in (1, 2):
    g = gradien(w)
    s = 0.9 * s + 0.1 * g ** 2
    w = w - 0.1 * g / np.sqrt(s + 1e-7)
    print(f"RMSprop  langkah {k}: g={g:.4f}",
          f"s={s:.4f} w={w:.4f}")
