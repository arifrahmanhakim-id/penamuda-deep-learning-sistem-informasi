"""Bab 11: membekukan lapisan dan laju belajar
berbeda untuk badan dan kepala di PyTorch."""
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

torch.manual_seed(11)
rng = np.random.default_rng(11)
d = load_digits()
X, y = d.images[:, None] / 16, d.target


def foto(G, k=1):           # geser 1 piksel + derau
    G = np.repeat(G, k, axis=0)
    g = rng.integers(-1, 2, (len(G), 2))
    G = np.stack([np.roll(a, tuple(s), (1, 2))
                  for a, s in zip(G, g)])
    G = G + rng.normal(0, .3, G.shape)
    return torch.tensor(np.clip(G, 0, 1)).float()


T = torch.tensor
Xs = foto(X[y < 5], 10)            # sumber
ys = T(np.repeat(y[y < 5], 10))
Xt, yt = foto(X[y >= 5]), T(y[y >= 5] - 5)
idx = torch.cat([torch.nonzero(yt == k)[:5, 0]
                 for k in range(5)])
uji = torch.ones(len(yt), dtype=bool)
uji[idx] = False

badan = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
    nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
    nn.ReLU(), nn.Flatten())


def latih(model, X, y, grup, epoch, batch):
    opt = torch.optim.Adam(grup)
    for _ in range(epoch):
        for i in torch.randperm(len(y)).split(batch):
            loss = nn.functional.cross_entropy(
                model(X[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        p = model(Xt[uji]).argmax(1)
    return (p == yt[uji]).float().mean().item()


model = nn.Sequential(badan, nn.Linear(512, 5))
latih(model, Xs, ys, model.parameters(), 30, 32)

kepala = nn.Linear(512, 5)        # kepala baru
model = nn.Sequential(badan, kepala)
for w in badan.parameters():
    w.requires_grad = False       # bekukan badan
n = sum(w.numel() for w in model.parameters()
        if w.requires_grad)
grup = [{"params": kepala.parameters(), "lr": 1e-2}]
a = latih(model, Xt[idx], yt[idx], grup, 100, 8)
print(f"ekstraksi ciri: dilatih {n}, akurasi {a:.3f}")

for w in badan.parameters():
    w.requires_grad = True        # buka kembali
grup = [{"params": badan.parameters(), "lr": 1e-5},
        {"params": kepala.parameters(), "lr": 1e-3}]
a = latih(model, Xt[idx], yt[idx], grup, 50, 8)
print(f"fine-tuning   : badan lr 1e-5, kepala 1e-3,",
      f"akurasi {a:.3f}")
