"""Bab 14: tiga kebijakan ambang pada model yang
dilatih dengan label lunas; ukuran keadilan saling
bertentangan bila tingkat lunas berbeda. 5 seed."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/pinjaman.csv")
ciri = ["gaji_juta", "lama_kerja", "telat_bayar"]


def ukur(s, d, y):          # s: disetujui, d: daerah
    st = [s[g].mean() for g in (~d, d)]
    tpr = [s[g & y].mean() for g in (~d, d)]
    ppv = [y[g & s].mean() for g in (~d, d)]
    return [st[1] / st[0], tpr[1] - tpr[0], *ppv,
            (s == y).mean()]


hasil = {}
for s in range(5):
    lat, uji = train_test_split(df, test_size=.4,
                                random_state=s)
    m = LogisticRegression().fit(lat[ciri], lat.lunas)
    p = m.predict_proba(uji[ciri])[:, 1]
    d = (uji.wilayah == "daerah").values
    y = uji.lunas.values == 1
    k = p[~d] >= .5                   # kota tetap 0,5
    # ambang daerah: persentase setuju sama (DP),
    # atau TPR sama (EO) dengan kota
    a_dp = np.quantile(p[d], 1 - k.mean())
    a_eo = np.quantile(p[d & y], 1 - k[y[~d]].mean())
    for nama, a in [("satu ambang", .5),
                    ("paritas (DP)", a_dp),
                    ("peluang (EO)", a_eo)]:
        sk = np.where(d, p >= a, p >= .5)
        hasil.setdefault(nama, []).append(
            ukur(sk, d, y))
print(f"{'kebijakan':<13}  rasio   dTPR  PPV-K"
      "  PPV-D  akur")
for nama, v in hasil.items():
    print(f"{nama:<13}" + "".join(
        f"{x:>7.3f}" for x in np.mean(v, 0)))
sb = np.max([np.std(v, 0) for v in hasil.values()], 0)
print(f"{'sb terbesar':<13}" + "".join(
    f"{x:>7.3f}" for x in sb))
