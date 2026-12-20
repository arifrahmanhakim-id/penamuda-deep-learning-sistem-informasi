"""Bab 3: perulangan pelatihan mini-batch PyTorch
yang ditulis lengkap."""
import torch
from sklearn.datasets import make_moons
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(1)
X, y = make_moons(1000, noise=0.2, random_state=0)
data = TensorDataset(torch.Tensor(X),
                     torch.Tensor(y)[:, None])
pemuat = DataLoader(data, batch_size=32, shuffle=True)

model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(),
                      nn.Linear(16, 16), nn.ReLU(),
                      nn.Linear(16, 1))
opt = torch.optim.Adam(model.parameters(), lr=0.005)
bce = nn.functional.binary_cross_entropy_with_logits

for epoch in range(1, 41):
    total = 0.0
    for xb, yb in pemuat:          # satu iterasi
        opt.zero_grad()            # 1. nolkan gradien
        loss = bce(model(xb), yb)  # 2. maju
        loss.backward()            # 3. mundur
        opt.step()                 # 4. perbarui bobot
        total += loss.item() * len(xb)
    if epoch in (1, 10, 20, 40):
        print(f"epoch {epoch:>2}: loss rata-rata",
              f"{total / 1000:.4f}")
X, y = data.tensors
akurasi = ((model(X) > 0) == y).float().mean()
print(f"akurasi latih: {akurasi:.3f}")
