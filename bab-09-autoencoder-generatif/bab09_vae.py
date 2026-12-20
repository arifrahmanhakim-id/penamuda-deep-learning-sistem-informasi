"""Bab 9: variational autoencoder (VAE) PyTorch yang
membangkitkan transaksi normal sintetis."""
import pandas as pd
import torch
from torch import nn

torch.manual_seed(9)
df = pd.read_csv("data/transaksi.csv")
asli = df[df.penipuan == 0].drop(columns="penipuan")
m, s = asli.mean(), asli.std()
X = torch.tensor(((asli - m) / s).values).float()


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        F = nn.Linear
        self.enc = nn.Sequential(   # -> mu, logvar
            F(6, 16), nn.ReLU(), F(16, 4))
        self.dec = nn.Sequential(   # z (2) -> x (6)
            F(2, 16), nn.ReLU(), F(16, 6))

    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=1)
        eps = torch.randn_like(mu)
        z = mu + torch.exp(logvar / 2) * eps
        return self.dec(z), mu, logvar


vae = VAE()
opt = torch.optim.Adam(vae.parameters(), lr=0.005)
for epoch in range(1, 301):
    xh, mu, logvar = vae(X)
    rekon = ((X - xh) ** 2).sum(1).mean()
    kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()
                 ).sum(1).mean()
    loss = rekon + kl
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch % 100 == 0:
        print(f"epoch {epoch}: rekonstruksi",
              f"{rekon:.3f}, KL {kl:.3f}")

with torch.no_grad():
    sd = (X - vae(X)[0]).std(0)      # sebaran sisa
    z = torch.randn(2000, 2)         # z ~ N(0, 1)
    baru = vae.dec(z) + sd * torch.randn(2000, 6)
baru = baru.numpy() * s.values + m.values
baru = pd.DataFrame(baru, columns=asli.columns)
print(pd.concat([asli.mean(), baru.mean(),
                 asli.std(), baru.std()], axis=1,
                keys=["rerata", "sintetis", "sd",
                      "sintetis"]).round(2))
baru.to_csv("data/sintetis.csv", index=False)
