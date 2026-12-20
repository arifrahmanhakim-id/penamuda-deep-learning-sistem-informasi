"""Bab 5: LeNet-5 dan satu blok residual (ResNet):
bentuk keluaran dan banyak parameter."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from tensorflow import keras

L = keras.layers
lenet = keras.Sequential([
    keras.Input((32, 32, 1)),
    L.Conv2D(6, 5, activation="tanh"),
    L.AveragePooling2D(2),
    L.Conv2D(16, 5, activation="tanh"),
    L.AveragePooling2D(2), L.Flatten(),
    L.Dense(120, "tanh"), L.Dense(84, "tanh"),
    L.Dense(10, "softmax")])
for ly in lenet.layers:
    print(f"{ly.name:<20}{ly.output.shape}",
          ly.count_params())
print("total", lenet.count_params())

# blok residual: keluaran = relu(F(x) + x)
x = keras.Input((8, 8, 16))
f = L.Conv2D(16, 3, padding="same",
             activation="relu")(x)
f = L.Conv2D(16, 3, padding="same")(f)
blok = keras.Model(x, L.ReLU()(L.Add()([f, x])))
print("blok residual:", blok.output.shape,
      "| parameter", blok.count_params())
