"""Bab 2: inisialisasi bobot x fungsi aktivasi pada
jaringan 10 lapisan tersembunyi (data digit)."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

X, y = load_digits(return_X_y=True)
X = StandardScaler().fit_transform(X)
Xl, Xu, yl, yu = train_test_split(
    X, y, test_size=0.3, random_state=0)
N = keras.initializers.RandomNormal
awal = {"N(0;0,01)": 0.01, "N(0;1)": 1.0,
        "Xavier": "glorot_normal", "He": "he_normal"}
LOSS = "sparse_categorical_crossentropy"
print("aktivasi init      sd lapisan-10  akurasi")
for akt in ["sigmoid", "tanh", "relu"]:
    for nama, ini in awal.items():
        sd, ak = [], []
        for seed in range(3):
            keras.utils.set_random_seed(seed)
            lap = [keras.layers.Dense(64, akt,
                kernel_initializer=N(stddev=ini)
                if type(ini) is float else ini)
                for _ in range(10)]
            m = keras.Sequential(
                [keras.Input((64,))] + lap
                + [keras.layers.Dense(10, "softmax")])
            a = Xl
            for ly in lap:
                a = ly(a)
            sd.append(np.std(a))
            m.compile(keras.optimizers.SGD(.05), LOSS,
                      metrics=["accuracy"])
            m.fit(Xl, yl, epochs=10, verbose=0)
            h = m.evaluate(Xu, yu, verbose=0)
            ak.append(h[1])
        s, mu = np.mean(sd), np.mean(ak)
        print(f"{akt:<8} {nama:<9} {s:>11.3g}",
              f"{mu:>8.3f} ±{np.std(ak):.3f}")
