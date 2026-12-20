"""Bab 6: klasifikasi sentimen dengan LSTM PyTorch."""
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(6)
d = pd.read_csv("data/ulasan.csv")
lat, uji = train_test_split(d, test_size=0.25,
                            random_state=6)
# kosakata dari data latih saja; 0 = pengisi,
# 1 = kata tak dikenal
kata = sorted(set(" ".join(lat.ulasan).split()))
indeks = {k: i + 2 for i, k in enumerate(kata)}


def ke_tensor(df):
    ids = [[indeks.get(k, 1) for k in u.split()][:8]
           for u in df.ulasan]
    X = torch.tensor([i + [0] * (8 - len(i))
                      for i in ids])
    return X, torch.Tensor(df.label.values)[:, None]


X_lat, y_lat = ke_tensor(lat)
X_uji, y_uji = ke_tensor(uji)


class Sentimen(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(kata) + 2, 8,
                                padding_idx=0)
        self.lstm = nn.LSTM(8, 16, batch_first=True)
        self.out = nn.Linear(16, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(self.emb(x))
        return self.out(h[-1])      # logit


model = Sentimen()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
bce = nn.BCEWithLogitsLoss()
for epoch in range(1, 41):
    for b in torch.randperm(len(X_lat)).split(32):
        opt.zero_grad()
        loss = bce(model(X_lat[b]), y_lat[b])
        loss.backward()
        opt.step()
    if epoch % 10 == 0:
        benar = (model(X_uji) > 0) == y_uji
        akurasi = benar.float().mean()
        print(f"epoch {epoch}: loss {loss:.4f},",
              f"akurasi uji {akurasi:.3f}")
