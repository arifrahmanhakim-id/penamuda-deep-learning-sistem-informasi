"""Bab 6: klasifikasi sentimen ulasan: rata-rata
embedding (tanpa urutan) vs LSTM (dengan urutan)."""
import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow import keras

L = keras.layers
keras.utils.set_random_seed(6)
d = pd.read_csv("data/ulasan.csv")
X_lat, X_uji, y_lat, y_uji = train_test_split(
    d.ulasan.values, d.label.values, test_size=0.25,
    random_state=6)
vek = L.TextVectorization(output_sequence_length=8)
vek.adapt(X_lat)
print("kosakata:", vek.vocabulary_size(), "kata")

lapisan = {
    "rata-rata": [L.GlobalAveragePooling1D()],
    "LSTM": [L.LSTM(16)]}
coba = ["barangnya bagus", "barangnya tidak bagus",
        "pengirimannya tidak lambat"]
riwayat = {}
for nama, isi in lapisan.items():
    m = keras.Sequential([
        keras.Input((1,), dtype="string"), vek,
        L.Embedding(vek.vocabulary_size(), 8), *isi,
        L.Dense(1, "sigmoid")])
    m.compile(loss="binary_crossentropy",
              optimizer="adam", metrics=["accuracy"])
    h = m.fit(X_lat, y_lat, epochs=80, verbose=0,
              validation_split=0.2)
    riwayat[nama] = h.history
    _, akurasi = m.evaluate(X_uji, y_uji, verbose=0)
    p = m.predict(np.array(coba, object), verbose=0)
    print(f"{nama}: parameter {m.count_params()},",
          f"akurasi uji {akurasi:.3f}")
    for k, pk in zip(coba, p.ravel()):
        print(f"  {k:<28}{pk:.3f}")
json.dump(riwayat, open("data/riwayat.json", "w"))
E = m.layers[1].get_weights()[0]   # embedding LSTM
np.savez("data/embedding.npz", E=E,
         kata=vek.get_vocabulary())
