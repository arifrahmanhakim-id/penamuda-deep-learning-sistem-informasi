"""Bab 12: penyesalan (regret) epsilon-greedy, UCB1,
dan Thompson sampling pada tiga spanduk, 20 seed."""
import numpy as np

p = np.array([0.04, 0.05, 0.08])   # bab12_bandit
T = 10000


def main(cara, seed):
    rng = np.random.default_rng(seed)
    n, v = np.zeros(3), np.zeros(3)  # tayang, rerata
    klik = np.zeros(3)
    for t in range(1, T + 1):
        if cara == "UCB1":
            n1 = np.maximum(n, 1)
            b = np.sqrt(2 * np.log(t) / n1)
            a = np.argmax(np.where(n == 0, 9, v + b))
        elif cara == "Thompson":
            a = np.argmax(rng.beta(1 + klik,
                                   1 + n - klik))
        elif rng.random() < cara:            # epsilon
            a = rng.integers(3)
        else:
            a = np.argmax(v)
        r = rng.random() < p[a]
        n[a] += 1
        klik[a] += r
        v[a] += (r - v[a]) / n[a]
    regret = T * p.max() - n @ p   # Pers. (12.4)
    return regret, n[2] / T


print("cara       penyesalan     tayang terbaik")
for cara in [0.01, 0.1, "UCB1", "Thompson"]:
    h = np.array([main(cara, s) for s in range(20)])
    nama = cara if type(cara) is str \
        else f"eps={cara}"
    print(f"{nama:<10}{h[:, 0].mean():>7.1f}"
          f" ±{h[:, 0].std():<5.1f}"
          f"{h[:, 1].mean():>9.1%}")
