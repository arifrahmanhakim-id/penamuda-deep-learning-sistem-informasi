"""Bab 12: Q-learning di dunia grid gudang 4 x 4.
Robot mulai di kiri atas (0), tujuan rak di kanan
bawah (15); sel 5, 7, 11 berisi tumpukan barang."""
import json

import numpy as np

HALANG, TUJUAN = {5, 7, 11}, 15
GERAK = [(-1, 0), (1, 0), (0, -1), (0, 1)]
PANAH = "^v<>"                 # atas bawah kiri kanan


def langkah(s, a, hukuman=-1):
    b, k = divmod(s, 4)
    b2, k2 = b + GERAK[a][0], k + GERAK[a][1]
    if not (0 <= b2 < 4 and 0 <= k2 < 4) or \
            b2 * 4 + k2 in HALANG:
        return s, -5, False            # menabrak
    s2 = b2 * 4 + k2
    if s2 == TUJUAN:
        return s2, 10, True
    return s2, hukuman, False


alfa, gamma = 0.5, 0.9


def latih(hukuman, episode=300, eps=0.1, seed=12):
    rng = np.random.default_rng(seed)
    Q, panjang = np.zeros((16, 4)), []
    for _ in range(episode):
        s, selesai, n = 0, False, 0
        while not selesai and n < 100:
            if rng.random() < eps:          # jelajah
                a = rng.integers(4)
            else:                        # manfaatkan
                a = int(np.argmax(Q[s]))
            s2, r, selesai = langkah(s, a, hukuman)
            sisa = 0 if selesai else Q[s2].max()
            target = r + gamma * sisa
            Q[s, a] += alfa * (target - Q[s, a])
            s, n = s2, n + 1
        panjang.append(n)
    return Q, panjang


if __name__ == "__main__":
    q, r, qmaks = 2.0, -1, 4.0     # hitungan tangan
    baru = q + alfa * (r + gamma * qmaks - q)
    print("Q baru =", baru)
    for h in [0, -1]:
        Q, p = latih(h)
        print(f"hukuman {h:2d}: rata-rata langkah",
              f"awal {np.mean(p[:10]):.1f},",
              f"akhir {np.mean(p[-10:]):.1f}")
        berkas = f"data/langkah_{-h}.json"
        json.dump(p, open(berkas, "w"))
    peta = ["#" if s in HALANG else "T" if s == TUJUAN
            else PANAH[int(np.argmax(Q[s]))]
            for s in range(16)]
    for b in range(4):
        print(" ".join(peta[b * 4:b * 4 + 4]))
    np.save("data/Q.npy", Q)
