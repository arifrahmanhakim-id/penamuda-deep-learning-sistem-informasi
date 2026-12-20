"""Bab 6: membuat ulasan produk sintetis berbahasa
Indonesia (positif = 1, negatif = 0). Kata "tidak"
membalik makna kata sifat sesudahnya."""
import csv
import random

random.seed(6)
BENDA = ["barang", "produk", "kemasan", "pengiriman",
         "pelayanan", "kualitas", "ukuran", "warna"]
SIFAT = {1: ["bagus", "cepat", "rapi", "awet",
             "ramah", "sesuai", "mantap",
             "memuaskan"],
         -1: ["jelek", "lambat", "rusak", "kotor",
              "kasar", "mengecewakan", "lecet",
              "palsu"]}
AWALAN = ["", "sangat ", "cukup ", "benar benar "]

baris = []
for _ in range(800):
    nilai, frasa = 0, []
    for _ in range(random.choice([1, 2])):
        arah = random.choice([1, -1])
        tidak = random.random() < 0.35
        nilai += -arah if tidak else arah
        frasa.append(random.choice(AWALAN)
                     + "tidak " * tidak
                     + random.choice(SIFAT[arah]))
    if nilai:                    # nilai 0 = campur
        teks = random.choice(BENDA) + "nya " + \
            " dan ".join(frasa)
        baris.append([teks, int(nilai > 0)])
with open("data/ulasan.csv", "w", newline="") as f:
    csv.writer(f).writerows([["ulasan", "label"],
                             *baris])
print(len(baris), "ulasan; contoh:", baris[:3])
