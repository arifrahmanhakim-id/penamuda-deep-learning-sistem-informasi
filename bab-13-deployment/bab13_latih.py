"""Bab 13: latih MLP deteksi penipuan lalu simpan
bobot, parameter standardisasi, dan metadata."""
import pandas as pd
import torch
from torch.nn.functional import \
    binary_cross_entropy_with_logits as bce
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split

from bab13_model import KOLOM, jaringan

torch.manual_seed(13)
df = pd.read_csv("data/transaksi.csv")
latih, uji = train_test_split(df, test_size=.3,
                              stratify=df.penipuan,
                              random_state=13)
T = lambda d: torch.tensor(d[KOLOM].values).float()
X, y = T(latih), torch.tensor(latih.penipuan.values)
rerata, sd = X.mean(0), X.std(0)
net = jaringan()
opt = torch.optim.Adam(net.parameters(), lr=0.01)
bobot = (y == 0).sum() / (y == 1).sum()
for _ in range(300):
    z = net((X - rerata) / sd)[:, 0]        # logit
    loss = bce(z, y.float(), pos_weight=bobot)
    opt.zero_grad()
    loss.backward()
    opt.step()
with torch.no_grad():
    z = net((T(uji) - rerata) / sd)[:, 0]
    p = torch.sigmoid(z)
r = recall_score(uji.penipuan, p >= 0.5)
paket = {"bobot": net.state_dict(), "rerata": rerata,
         "sd": sd, "ambang": 0.5, "versi": "1.0",
         "kolom": KOLOM, "recall_uji": round(r, 3),
         "data": "transaksi.csv"}
torch.save(paket, "model/penipuan-v1.pt")
print(f"recall uji {r:.3f};",
      "disimpan ke model/penipuan-v1.pt")
