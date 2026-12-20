"""Bab 6: membersihkan teks, kosakata, bag-of-words,
dan barisan indeks kata."""
import os
import re

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from sklearn.feature_extraction.text import \
    CountVectorizer
from tensorflow import keras

dok = ["Barangnya BAGUS dan pengiriman cepat!!",
       "Pengiriman lambat, barangnya tidak bagus.",
       "Pelayanan ramah dan cepat :)"]
# huruf kecil, ambil kata saja (buang tanda baca)
bersih = [" ".join(re.findall("[a-z]+", d.lower()))
          for d in dok]
print(bersih)

bow = CountVectorizer(stop_words=["dan"])
X = bow.fit_transform(bersih)
print(bow.get_feature_names_out())
print(X.toarray())

vek = keras.layers.TextVectorization(
    output_sequence_length=6)
vek.adapt(bersih)
print(vek.get_vocabulary())
print(vek(bersih).numpy())
