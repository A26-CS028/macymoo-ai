import pytest

from app.moobot import router as moobot_router
from app.moobot.gemini import GeminiUnavailable

BODY = {"message": "Berapa harga Mackster?", "context": "Mackster | Rp35.000"}
URL = "/v1/moobot/chat"


def test_health_tanpa_secret(client):
    r = client.get("/v1/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_dokumentasi_api_dimatikan(client, path):
    assert client.get(path).status_code == 404


def test_docs_enabled_bawaan_mati():
    from app.config import Settings

    assert Settings(internal_secret="x" * 32, _env_file=None).docs_enabled is False


def test_swagger_menyala_tetap_butuh_secret():
    from fastapi.testclient import TestClient

    from app.main import create_app

    c = TestClient(create_app(docs_enabled=True))
    assert c.get("/docs").status_code == 200
    assert c.get("/redoc").status_code == 404
    spec = c.get("/openapi.json").json()
    assert {"/v1/health", "/v1/moobot/chat", "/v1/moolabel/predict"} <= set(spec["paths"])
    # header secret muncul sebagai isian di Swagger
    params = spec["paths"]["/v1/moolabel/predict"]["post"]["parameters"]
    assert any(p["name"] == "x-internal-secret" and p["in"] == "header" for p in params)
    # Swagger tidak membuka akses: tanpa secret tetap 401
    body = {"items": [{"order_item_id": 1, "note": "saus pisah"}]}
    assert c.post("/v1/moolabel/predict", json=body).status_code == 401


@pytest.mark.parametrize("url,body", [
    (URL, BODY),
    ("/v1/moolabel/predict", {"items": [{"order_item_id": 1, "note": "saus pisah"}]}),
])
def test_secret_kosong_ditolak(client, url, body):
    assert client.post(url, json=body, headers={"X-Internal-Secret": ""}).status_code == 401


def test_path_tanpa_v1_tidak_ada(client, auth):
    assert client.get("/health").status_code == 404
    assert client.post("/moobot/chat", json=BODY, headers=auth).status_code == 404


def test_chat_tanpa_secret_ditolak(client):
    assert client.post(URL, json=BODY).status_code == 401


def test_chat_secret_salah_ditolak(client):
    r = client.post(URL, json=BODY, headers={"X-Internal-Secret": "salah"})
    assert r.status_code == 401


def test_chat_secret_benar_sesuai_kontrak(client, auth, monkeypatch):
    async def fake(message, context, *args):
        return "Rp35.000"

    monkeypatch.setattr(moobot_router, "ask_gemini", fake)
    r = client.post(URL, json=BODY, headers=auth)
    # field reply tetap; intent dan escalate adalah tambahan (side quest intent)
    assert r.status_code == 200 and r.json()["reply"] == "Rp35.000"
    assert set(r.json()) == {"reply", "intent", "escalate"}


def test_message_wajib(client, auth):
    r = client.post(URL, json={"context": "y"}, headers=auth)
    assert r.status_code == 422


def test_gemini_gagal_balas_503(client, auth, monkeypatch):
    async def boom(message, context, *args):
        raise GeminiUnavailable()

    monkeypatch.setattr(moobot_router, "ask_gemini", boom)
    assert client.post(URL, json=BODY, headers=auth).status_code == 503


def test_input_kosong_ditolak(client, auth):
    r = client.post(URL, json={"message": "", "context": "x"}, headers=auth)
    assert r.status_code == 422


def test_message_terlalu_panjang_ditolak(client, auth):
    r = client.post(URL, json={"message": "a" * 501, "context": "x"}, headers=auth)
    assert r.status_code == 422


def test_context_terlalu_panjang_ditolak(client, auth):
    r = client.post(URL, json={"message": "halo", "context": "x" * 8001}, headers=auth)
    assert r.status_code == 422


def test_secret_pendek_ditolak_saat_start():
    from pydantic import ValidationError

    from app.config import Settings

    with pytest.raises(ValidationError) as e:
        Settings(internal_secret="terlalu-pendek")
    assert "terlalu-pendek" not in str(e.value)  # nilai secret tidak ikut ke log


def test_thinking_level_salah_ditolak_saat_start():
    from pydantic import ValidationError

    from app.config import Settings

    with pytest.raises(ValidationError):
        Settings(internal_secret="x" * 32, gemini_thinking_level="lo")


def test_secret_non_ascii_ditolak(client):
    r = client.post(URL, json=BODY, headers={"X-Internal-Secret": b"\xe9" * 32})
    assert r.status_code == 401


def test_pesan_hanya_spasi_ditolak(client, auth):
    r = client.post(URL, json={"message": "   ", "context": "x"}, headers=auth)
    assert r.status_code == 422


def test_422_tidak_memantulkan_isi_pesan(client, auth):
    r = client.post(URL, json={"message": "RAHASIA-" + "x" * 600, "context": "y"}, headers=auth)
    assert r.status_code == 422
    assert "RAHASIA" not in r.text
