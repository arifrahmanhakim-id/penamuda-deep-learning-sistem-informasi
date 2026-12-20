"""Bab 15: aplikasi Streamlit daftar pelanggan
berisiko berhenti untuk tim pemasaran.
Jalankan: streamlit run bab15_app.py"""
import pandas as pd
import streamlit as st

from bab15_dampak import manfaat

df = pd.read_csv("data/uji_peluang.csv")
st.title("Pelanggan Berisiko Berhenti")
st.caption("Model churn v1 (MLP + regularisasi)")
persen = st.slider("Persen pelanggan dihubungi",
                   5, 50, 20, step=5)
k, tp, bersih = manfaat(df, persen)
a, b, c = st.columns(3)
a.metric("Dihubungi", f"{k:,}".replace(",", "."))
b.metric("Perkiraan tepat sasaran", tp)
juta = f"{bersih / 1e6:.1f}".replace(".", ",")
c.metric("Manfaat bersih", f"Rp {juta} juta")
st.subheader("10 pelanggan teratas")
atas = df.nlargest(10, "peluang")[
    ["peluang", "lama_bulan", "transaksi_3bln",
     "hari_terakhir", "keluhan"]]
gaya = "<style>td,th{padding:3px 12px}</style>"
st.html(gaya + atas.to_html(index=False))
