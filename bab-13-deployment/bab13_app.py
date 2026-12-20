"""Bab 13: aplikasi Streamlit pemeriksa transaksi.
Jalankan: streamlit run bab13_app.py"""
import streamlit as st

from bab13_model import muat, prediksi


@st.cache_resource              # muat model sekali
def model():
    return muat()


net, paket = model()
st.title("Pemeriksa Transaksi")
st.caption(f"Model versi {paket['versi']}, "
           f"recall uji {paket['recall_uji']}")
k1, k2 = st.columns(2)
data = {
    "nominal_log": k1.number_input(
        "Nominal (log rupiah)", value=12.0),
    "jam": k2.number_input("Jam transaksi", 0.0, 23.9,
                           14.0),
    "jarak_km": k1.number_input("Jarak kirim (km)",
                                value=10.0),
    "transaksi_24j": k2.number_input(
        "Transaksi 24 jam", 0, value=2),
    "umur_akun_th": k1.number_input(
        "Umur akun (tahun)", 0.0, value=3.0),
    "barang": k2.number_input("Banyak barang", 1,
                              value=2),
}
if st.button("Periksa"):
    h = prediksi(net, paket, data)
    st.metric("Peluang penipuan",
              f"{h['peluang']:.1%}")
    if h["tandai"]:
        st.error("Tahan transaksi dan teruskan ke "
                 "tim keamanan.")
    else:
        st.success("Transaksi dapat diproses.")
