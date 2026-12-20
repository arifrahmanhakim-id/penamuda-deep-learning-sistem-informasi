"""Bab 3: membandingkan pengoptimasi dan ukuran batch
pada data dua bulan sabit (Keras)."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from sklearn.datasets import make_moons
from tensorflow import keras

X, y = make_moons(1000, noise=0.2, random_state=0)


def model_baru():
    keras.utils.set_random_seed(1)
    return keras.Sequential([
        keras.Input((2,)),
        keras.layers.Dense(16, "relu"),
        keras.layers.Dense(16, "relu"),
        keras.layers.Dense(1, "sigmoid")])


opsi = {
    "SGD": keras.optimizers.SGD(0.05),
    "SGD+momentum": keras.optimizers.SGD(
        0.05, momentum=0.9),
    "RMSprop": keras.optimizers.RMSprop(0.005),
    "Adam": keras.optimizers.Adam(0.005),
}
hasil = {}
for nama, opt in opsi.items():
    m = model_baru()
    m.compile(optimizer=opt,
              loss="binary_crossentropy",
              metrics=["accuracy"])
    h = m.fit(X, y, epochs=40, batch_size=32,
              verbose=0).history
    L = hasil[nama] = h["loss"]
    print(f"{nama:<13} loss ep1={L[0]:.4f}",
          f"ep40={L[-1]:.4f}",
          f"akurasi={h['accuracy'][-1]:.3f}")
np.savetxt("data/loss_optimizer.csv",
           np.array(list(hasil.values())).T,
           delimiter=",", fmt="%.5f",
           header=",".join(hasil), comments="")

print("Ukuran batch (Adam, 40 epoch):")
for bs in [8, 32, 128, 1000]:
    m = model_baru()
    m.compile(optimizer=keras.optimizers.Adam(0.005),
              loss="binary_crossentropy")
    h = m.fit(X, y, epochs=40, batch_size=bs,
              verbose=0)
    it = int(np.ceil(1000 / bs)) * 40
    print(f"  batch {bs:>4}: {it:>5} iterasi,",
          f"loss akhir {h.history['loss'][-1]:.4f}")
