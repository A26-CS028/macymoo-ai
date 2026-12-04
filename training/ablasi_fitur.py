# Ablasi fitur: seberapa besar pengaruh tiap bagian fitur teks terhadap kinerja model.
# Model produksi memakai TF-IDF kata (1,2) + char_wb (2,5) setelah preprocess.clean. Di sini satu bagian
# diubah per varian, jenis model dibuat tetap (MooLabel: LinearSVC, sentimen: Logistic Regression,
# sama dengan model terpilih), dan C/class_weight dipilih ulang per varian dari CV train seperti train.py.
# Data test hanya dilaporkan, tidak dipakai memilih apa pun. Tidak ada model yang disimpan.
# Jalankan dari root repo: python -m training.ablasi_fitur  (sentimen ±beberapa menit)
import json
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from app.moolabel.labels import LABELS as MOOLABEL_LABELS
from app.moolabel.preprocess import PREP_VERSION, clean

REPORT = "training/reports/ablasi_fitur.json"
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


def kata(ngram=(1, 2)):
    return TfidfVectorizer(analyzer="word", ngram_range=ngram, sublinear_tf=True)


def char():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)


# nama -> (fitur, pakai preprocess.clean). Tanpa clean, teks mentah tetap di-lowercase oleh TfidfVectorizer.
VARIAN = {
    "kata (1,1)": (lambda: kata((1, 1)), True),
    "kata (1,2)": (lambda: kata(), True),
    "char_wb (2,5)": (char, True),
    "kata (1,2) + char_wb (2,5) [produksi]": (lambda: FeatureUnion([("word", kata()), ("char", char())]), True),
    "produksi tanpa preprocess.clean": (lambda: FeatureUnion([("word", kata()), ("char", char())]), False),
}
GRID_C = [0.1, 0.3, 1, 3, 10, 30, 100]
GRID_CW = [None, "balanced"]


def siapkan(teks, pakai_clean):
    return [clean(t) for t in teks] if pakai_clean else list(teks)


def moolabel():
    df = pd.read_csv("data/moolabel/moolabel_v2.csv")
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    if set(train["template_id"]) & set(test["template_id"]):
        raise SystemExit("template ada di train dan test")
    y_train, y_test = train[MOOLABEL_LABELS].values, test[MOOLABEL_LABELS].values
    hasil = {}
    for nama, (fitur, pakai_clean) in VARIAN.items():
        pipe = Pipeline([("tfidf", fitur()), ("clf", OneVsRestClassifier(LinearSVC(max_iter=10000, random_state=0)))])
        grid = GridSearchCV(pipe, {"clf__estimator__C": GRID_C, "clf__estimator__class_weight": GRID_CW},
                            scoring="f1_macro", cv=GroupKFold(n_splits=5))
        grid.fit(siapkan(train["note"], pakai_clean), y_train, groups=train["template_id"])
        # sama dengan train.py: label bila sigmoid(decision_function) > 0,5
        skor = 1 / (1 + np.exp(-grid.best_estimator_.decision_function(siapkan(test["note"], pakai_clean))))
        y_pred = (skor > 0.5).astype(int)
        hasil[nama] = {
            "C": grid.best_params_["clf__estimator__C"],
            "class_weight": grid.best_params_["clf__estimator__class_weight"],
            "f1_macro_cv_train": round(grid.best_score_, 4),
            "f1_macro_test": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
        }
        print("moolabel |", nama, "|", hasil[nama])
    return {"data": "data/moolabel/moolabel_v2.csv", "model": "LinearSVC (one-vs-rest)",
            "jumlah_train": len(train), "jumlah_test": len(test), "varian": hasil}


def sentimen():
    df = pd.read_csv("data/sentimen/sentimen_v1.csv")
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    if set(train["text"].str.lower()) & set(test["text"].str.lower()):
        raise SystemExit("teks ulasan ada di train dan test")
    y_train, y_test = train["label"].values, test["label"].values
    publik = (test["source"] == "prdect-id").values
    sintetis = (test["source"] == "sintetis").values
    hasil = {}
    for nama, (fitur, pakai_clean) in VARIAN.items():
        pipe = Pipeline([("tfidf", fitur()), ("clf", LogisticRegression(max_iter=2000))])
        grid = GridSearchCV(pipe, {"clf__C": GRID_C, "clf__class_weight": GRID_CW}, scoring="f1_macro",
                            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=0), n_jobs=-1)
        grid.fit(siapkan(train["text"], pakai_clean), y_train)
        y_pred = grid.best_estimator_.predict(siapkan(test["text"], pakai_clean))
        hasil[nama] = {
            "C": grid.best_params_["clf__C"],
            "class_weight": grid.best_params_["clf__class_weight"],
            "f1_macro_cv_train": round(grid.best_score_, 4),
            "f1_macro_test_prdect": round(f1_score(y_test[publik], y_pred[publik], average="macro"), 4),
            "f1_macro_test_sintetis_makanan": round(f1_score(y_test[sintetis], y_pred[sintetis], average="macro"), 4),
        }
        print("sentimen |", nama, "|", hasil[nama])
    return {"data": "data/sentimen/sentimen_v1.csv", "model": "Logistic Regression",
            "jumlah_train": len(train), "jumlah_test": len(test), "varian": hasil}


if __name__ == "__main__":
    mulai = time.time()
    laporan = {
        "catatan": "Satu bagian fitur diubah per varian; jenis model tetap; C/class_weight dipilih dari CV train per varian.",
        "prep_version": PREP_VERSION,
        "sklearn_version": sklearn.__version__,
        "moolabel": moolabel(),
        "sentimen": sentimen(),
    }
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(laporan, f, indent=2, ensure_ascii=False)
    print(f"disimpan ke {REPORT} ({time.time() - mulai:.0f} dtk)")
