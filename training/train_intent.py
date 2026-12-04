# Latih klasifikasi intent MooBot: Logistic Regression vs Linear SVM, fold CV dibagi per template.
# Jalankan dari root repo: python -m training.train_intent
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from app.intent.labels import LABELS
from app.intent.skor import skor_intent
from app.moolabel.preprocess import PREP_VERSION, clean

VERSI = "v1"
DATA = f"data/intent/intent_{VERSI}.csv"
REPORT = f"training/reports/metrics_intent_{VERSI}.json"
MODEL = f"models/intent-{VERSI}.joblib"

df = pd.read_csv(DATA)
train, test = df[df["split"] == "train"], df[df["split"] == "test"]
bocor = set(train["template_id"]) & set(test["template_id"])
if bocor:
    raise SystemExit(f"template ada di train dan test: {sorted(bocor)}")

x_train = [clean(t) for t in train["text"]]
x_test = [clean(t) for t in test["text"]]
y_train, y_test = train["intent"].values, test["intent"].values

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
    grid = GridSearchCV(pipe, params, scoring="f1_macro", cv=GroupKFold(n_splits=5))
    grid.fit(x_train, y_train, groups=train["template_id"])
    pipe = grid.best_estimator_
    assert list(pipe.classes_) == LABELS
    pred = np.array(LABELS)[skor_intent(pipe.decision_function(x_test)).argmax(axis=1)]
    hasil[name] = {
        "C": grid.best_params_["clf__C"],
        "class_weight": grid.best_params_["clf__class_weight"],
        "f1_macro_cv_train": round(grid.best_score_, 4),
        "f1_macro_test": round(f1_score(y_test, pred, average="macro"), 4),
        "laporan_test": classification_report(y_test, pred, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix_test": confusion_matrix(y_test, pred, labels=LABELS).tolist(),
    }
    pipes[name] = pipe
    print(name, "C =", hasil[name]["C"], "| F1-macro CV =", hasil[name]["f1_macro_cv_train"],
          "| F1-macro test =", hasil[name]["f1_macro_test"])

# Pilih dari CV (bukan test). Selisih di bawah BATAS_SERI dianggap seri, lalu logreg.
BATAS_SERI = 0.01
selisih = hasil["linsvm"]["f1_macro_cv_train"] - hasil["logreg"]["f1_macro_cv_train"]
best = "linsvm" if selisih > BATAS_SERI else "logreg"
model_version = f"{best}-intent-{VERSI}"
print("model terpilih:", model_version)

joblib.dump({
    "pipeline": pipes[best],
    "labels": LABELS,
    "model_version": model_version,
    "prep_version": PREP_VERSION,
    "sklearn_version": sklearn.__version__,
}, MODEL)
with open(MODEL, "rb") as f:
    sha = hashlib.sha256(f.read()).hexdigest()

with open(REPORT, "w", encoding="utf-8") as f:
    json.dump({
        "data": DATA, "jumlah_train": len(train), "jumlah_test": len(test),
        "labels": LABELS, "prep_version": PREP_VERSION, "sklearn_version": sklearn.__version__,
        "hasil": hasil, "terpilih": model_version, "model_sha256": sha,
    }, f, indent=2)
print("disimpan ke", REPORT, "dan", MODEL)
print("sha256:", sha)
