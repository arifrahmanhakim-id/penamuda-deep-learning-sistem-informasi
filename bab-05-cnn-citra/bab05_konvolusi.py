"""Bab 5: konvolusi, ReLU, dan max pooling dengan
NumPy, dicocokkan dengan lapisan Keras."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from tensorflow import keras

X = np.array([[3, 1, 0, 2, 4, 1], [2, 0, 1, 3, 1, 0],
              [1, 2, 3, 0, 2, 2], [0, 1, 2, 4, 1, 3],
              [2, 3, 1, 0, 0, 1], [1, 0, 2, 1, 3, 2]])
K = np.array([[1, 0, -1]] * 3)

jendela = np.lib.stride_tricks.sliding_window_view(
    X, (3, 3))                       # 4x4 jendela 3x3
Z = (jendela * K).sum(axis=(2, 3))   # konvolusi
A = np.maximum(Z, 0)                 # ReLU
# max pooling 2x2
P = A.reshape(2, 2, 2, 2).max(axis=(1, 3))
print("Z:\n", Z, "\nReLU:\n", A, "\npool:\n", P)

x = X.reshape(1, 6, 6, 1).astype("float32")
konv = keras.layers.Conv2D(1, 3, use_bias=False)
konv.build(x.shape)
konv.set_weights([K.reshape(3, 3, 1, 1)])
zk = konv(x)
pk = keras.layers.MaxPooling2D()(keras.ops.relu(zk))
print("Keras sama:", np.allclose(zk[0, ..., 0], Z),
      np.allclose(pk[0, ..., 0], P))
for p, s in [("valid", 1), ("same", 1),
             ("valid", 2)]:
    k = keras.layers.Conv2D(1, 3, s, padding=p)
    print(p, "stride", s, "->", k(x).shape[1:3])
