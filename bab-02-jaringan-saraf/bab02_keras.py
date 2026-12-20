"""Bab 2: jaringan saraf pertama dengan Keras
(klasifikasi bunga Iris, 3 kelas)."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

keras.utils.set_random_seed(42)
X, y = load_iris(return_X_y=True)
X_lat, X_uji, y_lat, y_uji = train_test_split(
    X, y, test_size=30, stratify=y, random_state=42)
sk = StandardScaler().fit(X_lat)
X_lat = sk.transform(X_lat)
X_uji = sk.transform(X_uji)

model = keras.Sequential([
    keras.Input((4,)),
    keras.layers.Dense(8, "relu"),
    keras.layers.Dense(3, "softmax")])
for ly in model.layers:
    print(ly.name, "parameter", ly.count_params())
model.compile(loss="sparse_categorical_crossentropy",
              optimizer="adam", metrics=["accuracy"])
model.fit(X_lat, y_lat, epochs=100, batch_size=16,
          verbose=0)
_, akurasi = model.evaluate(X_uji, y_uji, verbose=0)
print(f"Akurasi data uji: {akurasi:.4f}")
p = model.predict(X_uji[:3], verbose=0)
print("Peluang 3 bunga pertama:\n", p.round(3))
print("Tebakan:", p.argmax(axis=1),
      "sebenarnya:", y_uji[:3])
