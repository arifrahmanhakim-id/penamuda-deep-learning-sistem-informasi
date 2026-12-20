"""Bab 2: jaringan yang sama dengan PyTorch."""
import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

torch.manual_seed(42)
X, y = load_iris(return_X_y=True)
X_lat, X_uji, y_lat, y_uji = train_test_split(
    X, y, test_size=30, stratify=y, random_state=42)
sk = StandardScaler().fit(X_lat)
X_lat = torch.Tensor(sk.transform(X_lat))
X_uji = torch.Tensor(sk.transform(X_uji))
y_lat = torch.tensor(y_lat)
y_uji = torch.tensor(y_uji)

# keluaran berupa logit (tanpa softmax)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(),
                      nn.Linear(8, 3))
print("Banyak parameter:",
      sum(p.numel() for p in model.parameters()))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for epoch in range(100):
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(X_lat),
                                       y_lat)
    loss.backward()
    opt.step()
benar = model(X_uji).argmax(dim=1) == y_uji
print(f"Loss akhir: {loss:.4f}")
print(f"Akurasi data uji: {benar.float().mean():.4f}")
