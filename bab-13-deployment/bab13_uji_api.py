"""Bab 13: menguji API tanpa menyalakan server, lalu
mengukur latensi 200 permintaan."""
import time

import numpy as np

from bab13_api import app

klien = app.test_client()
print(klien.get("/kesehatan").get_json())
normal = {"nominal_log": 12.1, "jam": 14,
          "jarak_km": 8, "transaksi_24j": 1,
          "umur_akun_th": 4, "barang": 2}
curiga = {"nominal_log": 13.9, "jam": 2,
          "jarak_km": 120, "transaksi_24j": 6,
          "umur_akun_th": 0.2, "barang": 6}
cacat = dict(normal)
del cacat["barang"]                  # kolom hilang
for d in [normal, curiga, cacat]:
    r = klien.post("/prediksi", json=d)
    print(r.status_code, r.get_json())

waktu = []
for _ in range(200):
    t = time.perf_counter()
    klien.post("/prediksi", json=normal)
    waktu.append((time.perf_counter() - t) * 1000)
p95 = np.percentile(waktu, 95)
print(f"latensi median {np.median(waktu):.2f} ms,",
      f"persentil ke-95 {p95:.2f} ms")
