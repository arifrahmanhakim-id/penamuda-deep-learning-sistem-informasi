"""Bab 8: faktorisasi matriks dengan bias pengguna
dan bias produk di PyTorch."""
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(8)
df = pd.read_csv("data/rating.csv")
latih, uji = train_test_split(df, test_size=.2,
                              random_state=8)
mu = latih.rating.mean()


def T(d):
    return [torch.tensor(d[k].values) for k in
            ["pengguna", "produk", "rating"]]


class MF(nn.Module):
    def __init__(s, k=4):
        super().__init__()
        E = nn.Embedding
        s.p, s.bu = E(100, k), E(100, 1)   # pengguna
        s.q, s.bi = E(20, k), E(20, 1)     # produk
        for e in s.children():        # awal kecil
            nn.init.normal_(e.weight, 0, 0.1)

    def forward(s, u, i):
        dot = (s.p(u) * s.q(i)).sum(1)
        bias = s.bu(u)[:, 0] + s.bi(i)[:, 0]
        return mu + dot + bias


model = MF()
opt = torch.optim.Adam(model.parameters(), lr=0.02,
                       weight_decay=3e-3)
(u, i, r), (ut, it, rt) = T(latih), T(uji)
for epoch in range(1, 301):
    loss = ((model(u, i) - r) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch % 100 == 0:
        with torch.no_grad():
            e = ((model(ut, it) - rt) ** 2).mean()
        print(f"epoch {epoch}: RMSE latih",
              f"{loss.sqrt():.3f},",
              f"uji {e.sqrt():.3f}")
