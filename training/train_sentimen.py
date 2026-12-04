# Latih model sentimen ulasan (positif/negatif) dan bandingkan Logistic Regression vs Linear SVM.
# Data: PRDECT-ID (Sutoyo dkk. 2022, CC BY 4.0) + ulasan makanan sintetis buatan tim (kolom source),
# disiapkan di macymoo-ds/sentimen-dataset/prepare.py. Skor test dilaporkan per sumber.
# Jalankan dari root repo: python -m training.train_sentimen
import hashlib
import json

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from app.moolabel.preprocess import PREP_VERSION, clean
from app.sentimen.labels import LABELS

VERSI = "v2"
DATA = f"data/sentimen/sentimen_{VERSI}.csv"
REPORT = f"training/reports/metrics_sentimen_{VERSI}.json"
MODEL = f"models/sentimen-{VERSI}.joblib"

df = pd.read_csv(DATA)
train = df[df["split"] == "train"]
test = df[df["split"] == "test"]
bocor = set(train["text"].str.lower()) & set(test["text"].str.lower())
if bocor:
    raise SystemExit(f"{len(bocor)} teks ulasan ada di train dan test")

x_train = [clean(t) for t in train["text"]]
x_test = [clean(t) for t in test["text"]]
y_train = train["label"].values
y_test = test["label"].values
makanan = (test["category"] == "Food and Drink").values
publik = (test["source"] == "prdect-id").values
sintetis = (test["source"] == "sintetis").values

models = {
    "logreg": LogisticRegression(max_iter=2000),
    "linsvm": LinearSVC(max_iter=10000, random_state=0),
}
params = {"clf__C": [0.1, 0.3, 1, 3, 10, 30, 100], "clf__class_weight": [None, "balanced"]}

hasil, pipes = {}, {}
for name, model in models.items():
    pipe = Pipeline([
        ("tfidf", FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
        ])),
        ("clf", model),
    ])
    # C dan class_weight dipilih dari data train saja, 5 fold bertingkat per kelas
    grid = GridSearchCV(pipe, params, scoring="f1_macro", cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=0))
    grid.fit(x_train, y_train)
    pipe = grid.best_estimator_
    y_pred = pipe.predict(x_test)
    hasil[name] = {
        "C": grid.best_params_["clf__C"],
        "class_weight": grid.best_params_["clf__class_weight"],
        "f1_macro_cv_train": round(grid.best_score_, 4),
        "f1_macro_test": round(f1_score(y_test, y_pred, average="macro"), 4),
        "akurasi_test": round(accuracy_score(y_test, y_pred), 4),
        # skor utama: data publik PRDECT-ID saja (tanpa baris sintetis)
        "f1_macro_test_prdect": round(f1_score(y_test[publik], y_pred[publik], average="macro"), 4),
        # uji domain: ulasan makanan sintetis dengan template dan frasa yang tidak ada di train
        "f1_macro_test_sintetis_makanan": round(f1_score(y_test[sintetis], y_pred[sintetis], average="macro"), 4),
        "f1_per_kelas_test": {lab: round(f, 4) for lab, f in
                              zip(LABELS, f1_score(y_test, y_pred, average=None, labels=LABELS))},
        # baris = label asli, kolom = prediksi, urutan LABELS
        "confusion_matrix_test_prdect": confusion_matrix(y_test[publik], y_pred[publik], labels=LABELS).tolist(),
        # domain paling dekat dengan macyourmoo: ulasan kategori makanan dan minuman di data test
        "f1_macro_test_food_and_drink": round(f1_score(y_test[makanan], y_pred[makanan], average="macro"), 4),
        "jumlah_salah_test": int((y_test != y_pred).sum()),
    }
    pipes[name] = pipe
    print(name, "C =", hasil[name]["C"], "| F1-macro CV =", hasil[name]["f1_macro_cv_train"],
          "| test PRDECT =", hasil[name]["f1_macro_test_prdect"],
          "| test sintetis makanan =", hasil[name]["f1_macro_test_sintetis_makanan"],
          "| Food and Drink =", hasil[name]["f1_macro_test_food_and_drink"])

# Sama dengan MooLabel: model dipilih dari CV train, bukan dari test. Selisih < BATAS_SERI = seri -> logreg.
BATAS_SERI = 0.01
selisih_cv = hasil["linsvm"]["f1_macro_cv_train"] - hasil["logreg"]["f1_macro_cv_train"]
best = "linsvm" if selisih_cv > BATAS_SERI else "logreg"
model_version = f"sentimen-{best}-{VERSI}"
print("model terpilih:", model_version)

pipe = pipes[best]
# Skor API = sigmoid(decision_function) untuk kelas "positif", sama untuk kedua jenis model
if list(pipe.classes_) != sorted(LABELS):
    raise SystemExit(f"urutan kelas tidak terduga: {pipe.classes_}")
joblib.dump({
    "pipeline": pipe,
    "labels": LABELS,
    "positive_class": "positif",
    "model_version": model_version,
    "prep_version": PREP_VERSION,
    "sklearn_version": sklearn.__version__,
}, MODEL)

with open(MODEL, "rb") as f:
    model_sha256 = hashlib.sha256(f.read()).hexdigest()

laporan = {
    "data": DATA,
    "jumlah_train": len(train),
    "jumlah_test": len(test),
    "sumber": "PRDECT-ID (Sutoyo dkk. 2022, https://doi.org/10.17632/574v66hf2v.1, CC BY 4.0) + ulasan makanan sintetis tim",
    "jumlah_test_food_and_drink": int(makanan.sum()),
    "per_sumber": {f"{src}_{sp}": int(((df["source"] == src) & (df["split"] == sp)).sum())
                   for src in ("prdect-id", "sintetis") for sp in ("train", "test")},
    "per_kelas_train": train["label"].value_counts().to_dict(),
    "per_kelas_test": test["label"].value_counts().to_dict(),
    "prep_version": PREP_VERSION,
    "sklearn_version": sklearn.__version__,
    "hasil": hasil,
    "terpilih": model_version,
    "model_sha256": model_sha256,
}
with open(REPORT, "w", encoding="utf-8") as f:
    json.dump(laporan, f, indent=2, ensure_ascii=False)

print("disimpan ke", REPORT, "dan", MODEL)
print("sha256:", model_sha256)
