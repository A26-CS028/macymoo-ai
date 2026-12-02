import os

# Harus diatur sebelum app diimpor, karena Settings dibaca saat import.
os.environ["INTERNAL_SECRET"] = "test-secret-minimal-32-karakter-xx"
# Kosongkan key dari .env lokal supaya tes tidak pernah memanggil Gemini sungguhan.
os.environ["GEMINI_API_KEY"] = ""
# Tes memakai bawaan production (Swagger mati), walaupun .env lokal menyalakannya.
os.environ["DOCS_ENABLED"] = "false"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture()
def client():
    return TestClient(app)


@pytest.fixture()
def auth():
    return {"X-Internal-Secret": os.environ["INTERNAL_SECRET"]}
