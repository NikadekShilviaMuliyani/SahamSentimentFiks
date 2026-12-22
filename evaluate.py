"""Evaluasi ulang model v1 dan v2 pada test set tanpa melatih ulang."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, precision_recall_fscore_support

test = pd.read_csv("data/data_test.csv")
rows = []
for versi in ["v1", "v2"]:
    model = joblib.load(f"models/{versi}/model_sentimen.joblib")
    vec = joblib.load(f"models/{versi}/tfidf_vectorizer.joblib")
    pred = model.predict(vec.transform(test.text))
    p, r, f1, _ = precision_recall_fscore_support(test.label, pred, average="macro")
    rows.append({"versi": versi, "accuracy": accuracy_score(test.label, pred),
                 "macro_precision": p, "macro_recall": r, "macro_f1": f1})
    ConfusionMatrixDisplay.from_predictions(test.label, pred, cmap="Blues")
    plt.title(f"Confusion matrix {versi} (test)")
    plt.savefig(f"evaluasi/confusion_matrix_{versi}.png", dpi=150)
    plt.close()
    test.assign(prediksi=pred).query("label != prediksi")[["text", "label", "prediksi"]].to_csv(
        f"evaluasi/kesalahan_{versi}.csv", index=False)
pd.DataFrame(rows).round(4).to_csv("evaluasi/hasil_evaluasi.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
