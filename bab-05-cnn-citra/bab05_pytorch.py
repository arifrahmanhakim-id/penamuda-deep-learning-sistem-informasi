"""Bab 5: CNN digit yang sama dengan PyTorch."""
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(5)
dg = load_digits()
X = torch.tensor(dg.images / 16.0).float()[:, None]
y = torch.tensor(dg.target)
X_lat, X_uji, y_lat, y_uji = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=5)

model = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
    nn.MaxPool2d(2), nn.Flatten(), nn.Linear(128, 10))
opt = torch.optim.Adam(model.parameters())
for epoch in range(1, 31):
    for b in torch.randperm(len(X_lat)).split(32):
        loss = nn.functional.cross_entropy(
            model(X_lat[b]), y_lat[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    if epoch % 10 == 0:
        with torch.no_grad():
            benar = model(X_uji).argmax(1) == y_uji
        akurasi = benar.float().mean()
        print(f"epoch {epoch}: loss {loss:.4f},",
              f"akurasi uji {akurasi:.3f}")
