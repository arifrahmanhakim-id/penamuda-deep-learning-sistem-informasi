"""Bab 9: GAN satu dimensi: generator belajar meniru
sebaran nominal transaksi (log rupiah)."""
import pandas as pd
import torch
from torch import nn

torch.manual_seed(9)
df = pd.read_csv("data/transaksi.csv")
asli = df.nominal_log[df.penipuan == 0].values
asli = torch.tensor(asli).float()[:, None]
m, s = asli.mean(), asli.std()


def jaringan(masuk):
    return nn.Sequential(nn.Linear(masuk, 32),
                         nn.LeakyReLU(0.2),
                         nn.Linear(32, 1))


G, D = jaringan(4), jaringan(1)   # pemalsu, penilai
bce = nn.BCEWithLogitsLoss()
optG = torch.optim.Adam(G.parameters(), lr=5e-4,
                        betas=(0.5, 0.999))
optD = torch.optim.Adam(D.parameters(), lr=5e-4,
                        betas=(0.5, 0.999))
satu, nol = torch.ones(64, 1), torch.zeros(64, 1)
for langkah in range(1, 6001):
    i = torch.randint(0, len(asli), (64,))
    x = (asli[i] - m) / s           # sampel asli
    palsu = G(torch.randn(64, 4))
    lossD = bce(D(x), satu) \
        + bce(D(palsu.detach()), nol)
    optD.zero_grad()
    lossD.backward()
    optD.step()
    lossG = bce(D(palsu), satu)   # ingin dikira asli
    optG.zero_grad()
    lossG.backward()
    optG.step()
    if langkah % 2000 == 0:
        with torch.no_grad():
            g = G(torch.randn(2000, 4)) * s + m
        print(f"langkah {langkah}:",
              f"loss D {lossD:.3f}, G {lossG:.3f}",
              f"| palsu {g.mean():.2f}",
              f"sd {g.std():.2f}")
print(f"asli: rerata {m:.2f}, sd {s:.2f}")
torch.save(g, "data/gan.pt")
