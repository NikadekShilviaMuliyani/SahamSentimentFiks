# SahamSentiment: Analisis Sentimen Teks Pasar Saham Indonesia

Project UAS NLP (MKP04). Nikadek Shilvia Muliyani, 2313231005, IF23A.
Klasifikasi tiga kelas (Positive, Negative, Neutral) dengan TF-IDF dan Logistic Regression.

## Menjalankan (Python 3.12)
    pip install -r requirements.txt
    python app.py        # buka alamat lokal yang tampil (biasanya http://127.0.0.1:7860)
    python evaluate.py   # evaluasi ulang v1 dan v2 tanpa melatih ulang

Model sudah ada di `models/`, tidak perlu diunduh atau dilatih ulang.

## Isi repositori
| Berkas | Fungsi |
|---|---|
| app.py | Tahap online (Gradio): validasi, inferensi, log, feedback |
| preprocessing.py | Preprocessing (sama dengan UTS) dan penyamaran data pada log |
| evaluate.py | Skor, confusion matrix, dan daftar kesalahan |
| notebooks/UAS_NLP_Offline.ipynb | Kode offline: training, evaluasi, dan perbaikan (Google Colab) |
| models/v1, models/v2 | Model, vectorizer, pemetaan label, konfigurasi |
| data/ | Data train, validation, test hasil preprocessing |
| evaluasi/ | Bukti evaluasi dan analisis kesalahan |
| logs/ | Log anonim (berakhiran `_v1` berasal dari aplikasi Colab versi awal) |

## Contoh input dan output (v2)
| Input | Output |
|---|---|
| Harga saham perusahaan meningkat tajam dan investor mulai optimis. | Positif |
| Kinerja saham terus melemah dan investor mengalami kerugian besar. | Negatif |
| BBCA turun tapi saya tidak khawatir, malah waktunya nyicil. | Negatif (kasus sulit, kemungkinan keliru) |
| (kosong) | Peringatan teks kosong |

## Hasil
Validation Macro-F1: Logistic Regression 0,731; Naive Bayes 0,669.

| Test (326 data) | Accuracy | Macro-F1 |
|---|---|---|
| v1 | 0,7730 | 0,7367 |
| v2 | 0,7761 | 0,7395 |

v2 = v1 ditambah satu contoh feedback berlabel Neutral. Hanya 1 prediksi test yang berubah, jadi peningkatannya tidak berarti besar.

## Keterbatasan
- Setelah preprocessing, 6 teks validation dan 3 teks test sama persis dengan teks train.
- Kelas tidak seimbang; recall Neutral rendah (sekitar 0,53).
- Negasi informal dan bahasa gaul sering salah.
- Pada `log_feedback_v1.csv`, baris ke-3 berlabel Positive tetapi catatannya menyatakan seharusnya Neutral.
- Aplikasi Colab versi awal memiliki bug regex (URL tidak terhapus); sudah diperbaiki di `app.py`.

## Sumber
Data: IDSMSA, Mendeley Data, https://data.mendeley.com/datasets/tn4vzs8tdw/3 (CC BY 4.0), telah dibersihkan dan dibagi.
Model dilatih sendiri dari data tersebut dengan scikit-learn 1.6.1.
Bantuan AI: ChatGPT (diskusi dan penyusunan), Claude (format laporan UTS, perbaikan aplikasi, penyusunan repositori).
