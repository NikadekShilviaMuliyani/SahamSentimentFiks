"""Tahap online: analisis sentimen teks saham. Jalankan: python app.py"""
import json
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd

from preprocessing import anonimkan, preprocessing

ROOT = Path(__file__).parent
VERSI = "v2"
MODEL_DIR = ROOT / "models" / VERSI
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

model = joblib.load(MODEL_DIR / "model_sentimen.joblib")
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
label_map = json.loads((MODEL_DIR / "label_map.json").read_text(encoding="utf-8"))


def catat(nama, baris):
    path = LOG_DIR / nama
    pd.DataFrame([baris]).to_csv(path, mode="a", header=not path.exists(), index=False)


def prediksi(teks):
    mulai = time.perf_counter()
    bersih = preprocessing(teks or "")
    if not bersih:
        return "⚠️ Teks kosong atau tidak berisi huruf/angka.", "-", None
    fitur = vectorizer.transform([bersih])  # transform saja, tidak fit ulang
    if fitur.nnz == 0:
        return "⚠️ Tidak ada kata yang dikenali model. Gunakan teks bahasa Indonesia tentang saham.", "-", None
    label = str(model.predict(fitur)[0])
    skor = model.predict_proba(fitur)[0].max()
    ms = (time.perf_counter() - mulai) * 1000
    waktu = datetime.now().isoformat(timespec="seconds")
    catat("log_prediksi.csv", {"waktu": waktu, "versi": VERSI, "prediksi": label,
                               "skor": round(float(skor), 4), "respons_ms": round(ms, 3)})
    hasil = f"## {label_map[label]}\nSkor keyakinan model: {skor:.0%}"
    return hasil, f"{ms:.2f} ms", {"teks": anonimkan(teks), "label": label}


def simpan_feedback(terakhir, koreksi, catatan):
    if not terakhir:
        return "Lakukan analisis terlebih dahulu."
    if not koreksi:
        return "Pilih label yang benar."
    catat("log_feedback.csv", {"waktu": datetime.now().isoformat(timespec="seconds"), "versi": VERSI,
                               "teks": terakhir["teks"], "prediksi": terakhir["label"],
                               "label_koreksi": koreksi, "catatan": anonimkan(catatan or "")})
    return "Feedback tersimpan."


with gr.Blocks(title="SahamSentiment") as demo:
    gr.Markdown("# 📈 SahamSentiment\nAnalisis sentimen teks pasar saham Indonesia. Bukan rekomendasi investasi.\n\n"
                "Teks yang diberi feedback dicatat untuk perbaikan model. Jangan masukkan data pribadi.")
    masukan = gr.Textbox(label="Teks", lines=3)
    tombol = gr.Button("Analisis Sentimen", variant="primary")
    hasil = gr.Markdown()
    respons = gr.Textbox(label="Waktu respons")
    terakhir = gr.State(None)
    koreksi = gr.Radio(["Negative", "Neutral", "Positive"], label="Label yang benar")
    catatan = gr.Textbox(label="Catatan (opsional)")
    kirim = gr.Button("Kirim Feedback")
    status = gr.Markdown()
    tombol.click(prediksi, masukan, [hasil, respons, terakhir])
    kirim.click(simpan_feedback, [terakhir, koreksi, catatan], status)

if __name__ == "__main__":
    demo.launch()
