"""Bab 7: tokenisasi subkata Byte Pair Encoding
(BPE) sederhana pada kosakata kecil."""
from collections import Counter

frekuensi = {"pelanggan": 5, "pelayanan": 4,
             "layanan": 3, "langganan": 2}
kata = {tuple(k): f for k, f in frekuensi.items()}

for langkah in range(1, 7):
    pasangan = Counter()
    for simbol, f in kata.items():
        for p in zip(simbol, simbol[1:]):
            pasangan[p] += f
    (a, b), n = pasangan.most_common(1)[0]
    baru = {}
    for simbol, f in kata.items():
        s, i = [], 0
        while i < len(simbol):
            if simbol[i:i + 2] == (a, b):
                s.append(a + b)
                i += 2
            else:
                s.append(simbol[i])
                i += 1
        baru[tuple(s)] = f
    kata = baru
    print(f"gabung {langkah}: {a}+{b} ({n} kali)")
for simbol in kata:
    print(" ", " ".join(simbol))
