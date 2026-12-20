"""Bab 4: dropout, weight decay (L2), dan early
stopping yang ditulis sendiri di PyTorch."""
import copy

import torch
from sklearn.datasets import make_moons
from torch import nn

torch.manual_seed(5)
X, y = make_moons(1100, noise=0.35, random_state=2)
X, y = torch.Tensor(X), torch.Tensor(y)[:, None]
X_lat, y_lat, X_val, y_val = X[:100], y[:100], \
    X[100:], y[100:]

model = nn.Sequential(
    nn.Linear(2, 128), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(128, 1))
f_loss = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.003,
                       weight_decay=1e-3)

terbaik, tunggu, sabar = float("inf"), 0, 20
for epoch in range(1, 301):
    model.train()                 # dropout aktif
    opt.zero_grad()
    loss = f_loss(model(X_lat), y_lat)
    loss.backward()
    opt.step()
    model.eval()                  # dropout mati
    with torch.no_grad():
        v = f_loss(model(X_val), y_val).item()
    if v < terbaik:
        terbaik, tunggu, ep_baik = v, 0, epoch
        simpan = copy.deepcopy(model.state_dict())
    else:
        tunggu += 1
    if tunggu == sabar:
        break
model.load_state_dict(simpan)
akurasi = ((model(X_val) > 0) == y_val).float().mean()
print(f"berhenti di epoch {epoch},",
      f"bobot terbaik epoch {ep_baik}")
print(f"val_loss terbaik {terbaik:.4f},",
      f"akurasi validasi {akurasi:.3f}")
