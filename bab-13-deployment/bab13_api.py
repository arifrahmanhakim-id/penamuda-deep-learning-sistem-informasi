"""Bab 13: REST API Flask untuk model penipuan.
Jalankan: flask --app bab13_api run"""
from flask import Flask, jsonify, request

from bab13_model import muat, prediksi

app = Flask(__name__)
net, paket = muat()           # dimuat sekali saja


@app.get("/kesehatan")
def kesehatan():
    return {"status": "baik", "versi": paket["versi"]}


@app.post("/prediksi")
def api_prediksi():
    try:
        data = request.get_json()
        return prediksi(net, paket, data)
    except (ValueError, TypeError) as e:
        return jsonify(galat=str(e)), 400
