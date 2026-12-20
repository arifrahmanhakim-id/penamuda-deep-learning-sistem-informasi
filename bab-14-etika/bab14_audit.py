"""Bab 14: audit keadilan model persetujuan paylater
per wilayah, lalu mitigasi ambang per kelompok."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras
import numpy as np
import pandas as pd
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/pinjaman.csv")
latih, uji = train_test_split(df, test_size=.4,
                              random_state=14)
daerah = (uji.wilayah == "daerah").values
lunas = uji.lunas.values == 1
r = np.corrcoef(df.jarak_km, df.wilayah == "daerah")
print("korelasi jarak-daerah:", r[0, 1].round(3))


def latih_mlp(kolom, label):
    keras.utils.set_random_seed(14)
    sk = StandardScaler().fit(latih[kolom])
    m = keras.Sequential([keras.Input((len(kolom),)),
                          layers.Dense(8, "relu"),
                          layers.Dense(1, "sigmoid")])
    m.compile(optimizer="adam",
              loss="binary_crossentropy")
    m.fit(sk.transform(latih[kolom]), latih[label],
          epochs=30, verbose=0)
    x = sk.transform(uji[kolom])
    return m.predict(x, verbose=0)[:, 0]


def audit(nama, s):
    k, d = s[~daerah].mean(), s[daerah].mean()
    tk = s[~daerah & lunas].mean()        # TPR kota
    td = s[daerah & lunas].mean()         # TPR daerah
    akurasi = (s == lunas).mean()
    print(f"{nama:<11}{k:6.2f}{d:6.2f}{d / k:6.2f}"
          f"{tk:6.2f}{td:6.2f}{akurasi:6.2f}")


ciri = ["gaji_juta", "lama_kerja", "telat_bayar"]
kepala = ["st-K", "st-D", "rasio", "TPR-K", "TPR-D",
          "akur"]
print(f"{'model':<11}"
      + "".join(f"{h:>6}" for h in kepala))
pA = latih_mlp(ciri + ["jarak_km"], "disetujui")
audit("A", pA >= .5)
pB = latih_mlp(ciri, "disetujui")
audit("B", pB >= .5)
pC = latih_mlp(ciri, "lunas")
audit("C", pC >= .5)
# mitigasi: ambang daerah dibuat agar TPR = kota
tpr_k = (pB[~daerah & lunas] >= .5).mean()
ambang = np.quantile(pB[daerah & lunas], 1 - tpr_k)
audit("B+ambang", np.where(daerah, pB >= ambang,
                           pB >= .5))
print(f"ambang kota 0.5, ambang daerah {ambang:.3f}")
np.savez("data/peluang.npz", A=pA, B=pB, C=pC,
         daerah=daerah, lunas=lunas)
