"""Bab 10: memilih ambang regresi logistik menurut
untung-rugi bisnis, bukan menurut akurasi."""
import numpy as np

p = np.load("data/p_log.npy")      # peluang penipuan
y = np.load("data/y_uji.npy")
RUGI, PERIKSA = 2_000_000, 50_000   # rupiah per kasus
print("ambang  TP  FP  FN   manfaat bersih (Rp)")
for t in [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
    tanda = p > t
    tp = (tanda & (y == 1)).sum()
    fp = (tanda & (y == 0)).sum()
    fn = (~tanda & (y == 1)).sum()
    bersih = tp * RUGI - (tp + fp) * PERIKSA
    print(f"{t:6.2f} {tp:3d} {fp:3d} {fn:3d}",
          f"{bersih:>14,}".replace(",", "."))
