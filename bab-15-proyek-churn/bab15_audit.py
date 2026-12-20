"""Bab 15: audit keadilan kebijakan "hubungi 10% skor
teratas" per wilayah (Bab 14)."""
import pandas as pd

df = pd.read_csv("data/uji_peluang.csv")
batas = df.peluang.quantile(0.9)       # 10% teratas
df["dihubungi"] = df.peluang >= batas
print(f"ambang skor 10% teratas: {batas:.3f}")
for w, g in df.groupby("wilayah"):
    b = g[g.berhenti == 1]
    print(f"{w:<7} n {len(g):>4}  dihubungi",
          f"{g.dihubungi.mean():.3f}  berhenti",
          f"{g.berhenti.mean():.3f}  TPR",
          f"{b.dihubungi.mean():.3f}")
