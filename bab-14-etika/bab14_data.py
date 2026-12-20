"""Bab 14: data sintetis pengajuan paylater. Label
`lunas` = hasil uji coba (semua pemohon disetujui);
`disetujui` = keputusan petugas lama yang bias."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(14)
n = 3000
daerah = rng.random(n) < 0.4
gaji = rng.lognormal(np.log(6), .4, n)
gaji = gaji * (1 - .1 * daerah)       # daerah -10%
kerja = rng.gamma(2, 2, n).round(1)
telat = rng.poisson(1, n)
jarak = np.where(daerah, rng.normal(400, 120, n),
                 rng.normal(40, 20, n))
jarak = jarak.clip(5).round()        # km ke gudang
skor = .5 * gaji + .3 * kerja - 1.2 * telat - 2.5
lunas = rng.random(n) < 1 / (1 + np.exp(-skor))
# petugas lama: syarat lebih berat bagi daerah
acak = rng.normal(0, 1, n)
disetujui = skor - 1.5 * daerah + acak > 0
df = pd.DataFrame({
    "gaji_juta": gaji.round(2), "lama_kerja": kerja,
    "telat_bayar": telat, "jarak_km": jarak,
    "wilayah": np.where(daerah, "daerah", "kota"),
    "disetujui": disetujui.astype(int),
    "lunas": lunas.astype(int)})
df.to_csv("data/pinjaman.csv", index=False)
print(df.groupby("wilayah")[["gaji_juta", "jarak_km",
                             "disetujui", "lunas"]]
      .mean().round(2))
