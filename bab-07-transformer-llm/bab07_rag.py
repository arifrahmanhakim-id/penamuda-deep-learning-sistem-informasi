"""Bab 7: tahap pencarian pada RAG: cari dokumen
kebijakan yang paling mirip dengan pertanyaan, lalu
susun prompt untuk LLM."""
import numpy as np
from sklearn.feature_extraction.text import \
    TfidfVectorizer

dok = ["pengembalian barang paling lambat 7 hari",
       "ongkos kirim gratis di atas 100 ribu rupiah",
       "bayar dengan transfer bank atau di tempat",
       "barang rusak diganti baru dengan bukti foto"]
tanya = "berapa hari batas pengembalian barang rusak?"

tfidf = TfidfVectorizer()
D = tfidf.fit_transform(dok)
q = tfidf.transform([tanya])
skor = (D @ q.T).toarray().ravel()  # kosinus
print("skor kosinus:", skor.round(3))
dua = np.argsort(skor)[::-1][:2]
konteks = "\n".join(f"- {dok[i]}" for i in dua)
print(f"""PROMPT:
Jawab hanya berdasarkan kebijakan berikut.
Bila tidak ada jawabannya, katakan tidak tahu.
{konteks}
Pertanyaan: {tanya}""")
