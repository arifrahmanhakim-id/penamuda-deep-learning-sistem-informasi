# Kode Sumber — *Deep Learning untuk Sistem Informasi*

Pendamping buku **Deep Learning untuk Sistem Informasi** karya **Arif Rahman Hakim dan Nur Ichsan Utama**.

Semua kode di buku tersedia di sini, sehingga Anda dapat **menjalankan setiap
contoh dan mencocokkan angkanya dengan buku tanpa mengetik ulang**. Kode diuji dengan
Python 3.12 dan flask 3.0.3, matplotlib 3.9.2, numpy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, scipy 1.13.1, streamlit 1.40.1, tensorflow 2.16.2, torch 2.2.2.

## Persiapan (sekali saja)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dua cara menjalankan

1. **Terminal.** Masuk ke folder bab, lalu jalankan skripnya:
   ```bash
   cd bab-02-jaringan-saraf
   python bab02_keras.py
   ```
2. **Jupyter Notebook.** Buka berkas `.ipynb` di folder bab (misalnya
   `bab-02-jaringan-saraf/bab-02-jaringan-saraf.ipynb`) lalu *Run All*.

> Jalankan skrip atau notebook **dari dalam folder babnya** agar folder `data/`
> terbaca. Skrip `*_grafik.py` menyimpan gambarnya di folder `gambar/`.

## Isi per bab

| Folder | Bab | Berkas kode |
|---|---|---|
| `bab-01-dl-sistem-informasi/` | BAB 1 — Deep Learning dalam Sistem Informasi | `bab01_ukuran_data.py`, `bab01_lingkungan.py`, `bab01_eksperimen.py`, `bab01_grafik.py` |
| `bab-02-jaringan-saraf/` | BAB 2 — Neuron dan Jaringan Saraf Tiruan | `bab02_xor.py`, `bab02_neuron.py`, `bab02_keras.py`, `bab02_pytorch.py`, `bab02_eksperimen.py`, `bab02_grafik.py` |
| `bab-03-pelatihan/` | BAB 3 — Melatih Jaringan: Loss dan Optimisasi | `bab03_loss.py`, `bab03_gd.py`, `bab03_backprop.py`, `bab03_rantai.py`, `bab03_optimizer.py`, `bab03_pytorch.py`, `bab03_eksperimen.py`, `bab03_grafik.py` |
| `bab-04-generalisasi/` | BAB 4 — Overfitting dan Generalisasi | `bab04_polinomial.py`, `bab04_kfold.py`, `bab04_regularisasi.py`, `bab04_hitung.py`, `bab04_augmentasi.py`, `bab04_tuning.py`, `bab04_pytorch.py`, `bab04_eksperimen.py`, `bab04_grafik.py` |
| `bab-05-cnn-citra/` | BAB 5 — CNN untuk Citra | `bab05_konvolusi.py`, `bab05_cnn.py`, `bab05_augmentasi.py`, `bab05_evaluasi.py`, `bab05_roc.py`, `bab05_arsitektur.py`, `bab05_pytorch.py`, `bab05_eksperimen.py`, `bab05_grafik.py` |
| `bab-06-teks-rnn/` | BAB 6 — Teks dan Jaringan Berulang | `bab06_teks.py`, `bab06_embedding.py`, `bab06_rnn.py`, `bab06_data.py`, `bab06_sentimen.py`, `bab06_pytorch.py`, `bab06_eksperimen.py`, `bab06_grafik.py` |
| `bab-07-transformer-llm/` | BAB 7 — Attention, Transformer, dan LLM | `bab07_attention.py`, `bab07_bpe.py`, `bab07_gpt_mini.py`, `bab07_suhu.py`, `bab07_rag.py`, `bab07_eksperimen.py`, `bab07_grafik.py` |
| `bab-08-rekomendasi/` | BAB 8 — Sistem Rekomendasi | `bab08_cf.py`, `bab08_mf.py`, `bab08_data.py`, `bab08_ncf.py`, `bab08_pytorch.py`, `bab08_eksperimen.py`, `bab08_grafik.py` |
| `bab-09-autoencoder-generatif/` | BAB 9 — Autoencoder dan AI Generatif | `bab09_data.py`, `bab09_autoencoder.py`, `bab09_vae.py`, `bab09_gan.py`, `bab09_difusi.py`, `bab09_eksperimen.py`, `bab09_grafik.py` |
| `bab-10-rancang-solusi/` | BAB 10 — Merancang Solusi Deep Learning | `bab10_garis_dasar.py`, `bab10_ukuran.py`, `bab10_biaya.py`, `bab10_eksperimen.py`, `bab10_grafik.py` |
| `bab-11-transfer-learning/` | BAB 11 — Transfer Learning dan Fine-Tuning | `bab11_transfer.py`, `bab11_pytorch.py`, `bab11_eksperimen.py`, `bab11_grafik.py` |
| `bab-12-reinforcement/` | BAB 12 — Reinforcement Learning | `bab12_qlearning.py`, `bab12_bandit.py`, `bab12_dqn.py`, `bab12_eksperimen.py`, `bab12_grafik.py` |
| `bab-13-deployment/` | BAB 13 — Deployment Model | `bab13_model.py`, `bab13_latih.py`, `bab13_api.py`, `bab13_uji_api.py`, `bab13_app.py`, `bab13_drift.py`, `bab13_eksperimen.py` |
| `bab-14-etika/` | BAB 14 — Etika, Bias, dan Tata Kelola AI | `bab14_data.py`, `bab14_audit.py`, `bab14_penjelasan.py`, `bab14_eksperimen.py`, `bab14_grafik.py` |
| `bab-15-proyek-churn/` | BAB 15 — Proyek Terpadu: Prediksi Pelanggan Berhenti | `bab15_data.py`, `bab15_model.py`, `bab15_dampak.py`, `bab15_audit.py`, `bab15_app.py`, `bab15_eksperimen.py`, `bab15_grafik.py` |

## Dataset

Folder `dataset/` berisi salinan semua data buku dalam format CSV, diberi awalan
nomor bab. Semua data sintetis dan sengaja dibuat kecil agar dapat dilatih di laptop tanpa GPU.

| Berkas | Asal | Keterangan |
|---|---|---|
| `bab-01_ukuran_data.csv` | `bab-01-dl-sistem-informasi/` | 7 baris; kolom: n,logistik,jaringan |
| `bab-03_jejak_eta0.1.csv` | `bab-03-pelatihan/` | 20 baris; kolom: 0.000000 |
| `bab-03_jejak_eta0.5.csv` | `bab-03-pelatihan/` | 20 baris; kolom: 0.000000 |
| `bab-03_jejak_eta0.9.csv` | `bab-03-pelatihan/` | 20 baris; kolom: 0.000000 |
| `bab-03_jejak_eta1.1.csv` | `bab-03-pelatihan/` | 20 baris; kolom: 0.000000 |
| `bab-03_loss_optimizer.csv` | `bab-03-pelatihan/` | 40 baris; kolom: SGD,SGD+momentum,RMSprop,Adam |
| `bab-04_poli_koef1.csv` | `bab-04-generalisasi/` | 1 baris; kolom: -1.561568249724634816e+00 |
| `bab-04_poli_koef3.csv` | `bab-04-generalisasi/` | 3 baris; kolom: 2.198924175532798841e+01 |
| `bab-04_poli_koef9.csv` | `bab-04-generalisasi/` | 9 baris; kolom: 9.094393303033468328e+03 |
| `bab-04_poli_latih.csv` | `bab-04-generalisasi/` | 11 baris; kolom: 0.00000,0.08320 |
| `bab-06_ulasan.csv` | `bab-06-teks-rnn/` | 608 baris; kolom: ulasan,label |
| `bab-07_ulasan.csv` | `bab-07-transformer-llm/` | 608 baris; kolom: ulasan,label |
| `bab-08_produk.csv` | `bab-08-rekomendasi/` | 20 baris; kolom: produk,kategori |
| `bab-08_rating.csv` | `bab-08-rekomendasi/` | 997 baris; kolom: pengguna,produk,rating |
| `bab-09_sintetis.csv` | `bab-09-autoencoder-generatif/` | 2000 baris; kolom: nominal_log,jam,jarak_km,transaksi_24j,umur_akun_th,barang |
| `bab-09_transaksi.csv` | `bab-09-autoencoder-generatif/` | 2040 baris; kolom: nominal_log,jam,jarak_km,transaksi_24j,umur_akun_th,barang,penipuan |
| `bab-10_transaksi.csv` | `bab-10-rancang-solusi/` | 2040 baris; kolom: nominal_log,jam,jarak_km,transaksi_24j,umur_akun_th,barang,penipuan |
| `bab-13_transaksi.csv` | `bab-13-deployment/` | 2040 baris; kolom: nominal_log,jam,jarak_km,transaksi_24j,umur_akun_th,barang,penipuan |
| `bab-14_pinjaman.csv` | `bab-14-etika/` | 3000 baris; kolom: gaji_juta,lama_kerja,telat_bayar,jarak_km,wilayah,disetujui,lunas |
| `bab-15_pelanggan.csv` | `bab-15-proyek-churn/` | 20000 baris; kolom: lama_bulan,transaksi_3bln,belanja_juta,hari_terakhir,keluhan,pakai_voucer,aplikasi,wilayah,berhenti |
| `bab-15_uji_peluang.csv` | `bab-15-proyek-churn/` | 4000 baris; kolom: lama_bulan,transaksi_3bln,belanja_juta,hari_terakhir,keluhan,pakai_voucer,aplikasi,wilayah,berhenti,peluang |

## Pendamping Pembaca

`Pendamping-Pembaca.pdf` berisi tanya jawab, proyek mandiri, dan uji pemahaman untuk setiap bab. Kunci
jawaban tidak dipublikasikan; pengajar dapat memintanya kepada penulis melalui penerbit.

## Lisensi

Kode boleh digunakan, diubah, dan dibagikan untuk keperluan belajar dan mengajar
dengan menyebutkan sumbernya.

## Presentasi per bab

Folder `presentasi/` berisi `00-Tentang-Buku.pptx` (pengenalan buku) dan 15 berkas PowerPoint (`Bab-NN-<judul>.pptx`), satu untuk setiap bab,
untuk mengajar, seminar, atau belajar mandiri. Setiap berkas mengikuti urutan buku: konsep, rumus beserta keterangannya,
contoh perhitungan langkah demi langkah, tabel, kode program, gambar dan keluaran asli, contoh soal dan pembahasannya,
rangkuman, diskusi, praktik mandiri, uji pemahaman (tanpa kunci), dan latihan. Setiap subbab menjadi satu bagian (*section*)
sehingga pengajar mudah memilih slide yang dipakai. Penjelasan ada di catatan pembicara (*speaker notes*).
