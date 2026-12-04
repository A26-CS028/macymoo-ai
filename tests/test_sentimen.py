import json
from pathlib import Path

import pytest

from app.config import settings
from app.sentimen import model

URL = "/v1/sentiment/predict"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def cache_bersih():
    yield
    model.load_model.cache_clear()


def kirim(client, auth, *teks):
    items = [{"review_id": i, "text": t} for i, t in enumerate(teks, 1)]
    return client.post(URL, json={"items": items}, headers=auth)


def test_tanpa_secret_401(client):
    body = {"items": [{"review_id": 1, "text": "enak banget"}]}
    assert client.post(URL, json=body).status_code == 401
    assert client.post(URL, json=body, headers={"X-Internal-Secret": "salah"}).status_code == 401


def test_sesuai_kontrak_dan_arah_skor(client, auth):
    r = kirim(client, auth, "Mackster enak banget, kejunya lumer!", "kecewa banget, udah dingin pas sampe")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"model_version", "items"}
    assert body["model_version"] == "sentimen-logreg-v2"
    pos, neg = body["items"]
    assert set(pos) == {"review_id", "label", "score"}
    assert (pos["review_id"], pos["label"]) == (1, "positif") and pos["score"] > 0.5
    assert (neg["review_id"], neg["label"]) == (2, "negatif") and neg["score"] < 0.5


def test_slang_dan_negasi_dari_uji_demo(client, auth):
    # "gokil rasanya" dibaca negatif oleh v1 saat demo; keluhan berslang harus tetap negatif
    r = kirim(client, auth, "gokil rasanya", "tidak mengecewakan", "gokil lamanya, dua jam baru sampe")
    assert [i["label"] for i in r.json()["items"]] == ["positif", "positif", "negatif"]


@pytest.mark.parametrize("body", [
    {"items": []},
    {"items": [{"review_id": 1, "text": "   "}]},
    {"items": [{"review_id": 1, "text": "a" * 501}]},
    {"items": [{"review_id": "x", "text": "enak"}]},
    {"items": [{"review_id": i, "text": "enak"} for i in range(201)]},
])
def test_input_tidak_valid_422(client, auth, body):
    assert client.post(URL, json=body, headers=auth).status_code == 422


def test_model_hilang_503(client, auth, monkeypatch):
    monkeypatch.setattr(settings, "sentimen_model_path", "models/tidak-ada.joblib")
    assert kirim(client, auth, "enak").status_code == 503


def test_model_diganti_503(client, auth, monkeypatch):
    monkeypatch.setattr(settings, "sentimen_model_sha256", "0" * 64)
    assert kirim(client, auth, "enak").status_code == 503


def test_model_repo_cocok_dengan_laporan():
    laporan = json.loads((ROOT / "training/reports/metrics_sentimen_v2.json").read_text(encoding="utf-8"))
    assert laporan["model_sha256"] == settings.sentimen_model_sha256
    assert laporan["terpilih"] == "sentimen-logreg-v2"
    assert model.load_model()["model_version"] == laporan["terpilih"]
