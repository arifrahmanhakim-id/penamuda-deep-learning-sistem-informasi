"""Bab 13: pipeline inferensi yang dipakai bersama
oleh API dan aplikasi: muat, periksa, standarkan,
prediksi."""
import torch
from torch import nn

KOLOM = ["nominal_log", "jam", "jarak_km",
         "transaksi_24j", "umur_akun_th", "barang"]


def jaringan():
    return nn.Sequential(nn.Linear(6, 16), nn.ReLU(),
                         nn.Linear(16, 1))


def muat(berkas="model/penipuan-v1.pt"):
    paket = torch.load(berkas)
    net = jaringan()
    net.load_state_dict(paket["bobot"])
    net.eval()                       # mode inferensi
    return net, paket


def prediksi(net, paket, data):
    hilang = [k for k in KOLOM if k not in data]
    if hilang:
        raise ValueError(f"kolom hilang: {hilang}")
    x = torch.tensor([[float(data[k])
                       for k in KOLOM]])
    x = (x - paket["rerata"]) / paket["sd"]
    with torch.no_grad():
        p = torch.sigmoid(net(x)).item()
    return {"peluang": round(p, 4),
            "tandai": p >= paket["ambang"],
            "versi": paket["versi"]}
