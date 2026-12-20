"""Bab 7: self-attention berskala dengan NumPy,
causal mask, lalu dicek dengan PyTorch."""
import numpy as np
import torch
from torch.nn.functional import \
    scaled_dot_product_attention as sdpa

kata = ["barang", "tidak", "bagus"]
X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
Q = K = V = X                  # tanpa proyeksi W


def attention(Q, K, V, causal=False):
    skor = Q @ K.T / np.sqrt(K.shape[1])
    if causal:                 # tutup kata sesudahnya
        skor[np.triu_indices(len(Q), 1)] = -np.inf
    e = np.exp(skor)
    bobot = e / e.sum(axis=1, keepdims=True)
    return bobot @ V, bobot


for causal in [False, True]:
    Z, A = attention(Q, K, V, causal)
    print("causal" if causal else "biasa",
          "\nbobot:\n", A.round(4), "\nkeluaran:\n",
          Z.round(4))
    t = torch.tensor(X)
    print("PyTorch sama:", np.allclose(
        sdpa(t, t, t, is_causal=causal).numpy(), Z))
np.save("data/bobot.npy", attention(Q, K, V)[1])
