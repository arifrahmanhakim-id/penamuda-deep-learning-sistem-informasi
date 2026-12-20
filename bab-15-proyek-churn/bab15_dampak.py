"""Bab 15: dampak bisnis kampanye retensi menurut
persentase pelanggan yang dihubungi."""
import numpy as np
import pandas as pd

NILAI = 1_200_000     # margin setahun per pelanggan
VOUCER = 50_000       # biaya per pelanggan dihubungi
BERHASIL = 30         # persen yang batal berhenti


def manfaat(df, persen):
    k = int(len(df) * persen / 100)
    tp = int(df.nlargest(k, "peluang").berhenti.sum())
    selamat = tp * BERHASIL / 100 * NILAI
    return k, tp, round(selamat - k * VOUCER)


def cetak(label, k, tp, b):
    rp = f"{b:>12,}".replace(",", ".")
    print(f"{label:<6}{k:>5}{tp:>7}   {rp}")


if __name__ == "__main__":
    df = pd.read_csv("data/uji_peluang.csv")
    print(len(df), "pelanggan,", df.berhenti.sum(),
          "akan berhenti")
    print("hubungi orang  tepat  manfaat bersih (Rp)")
    for persen in [5, 10, 20, 30, 100]:
        cetak(f"{persen}%", *manfaat(df, persen))
    rng = np.random.default_rng(15)
    acak = df.assign(peluang=rng.random(len(df)))
    cetak("acak", *manfaat(acak, 10))
