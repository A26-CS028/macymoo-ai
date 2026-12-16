from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .config import settings
from .health import router as health_router
from .moobot.router import router as moobot_router
from .moolabel.router import router as moolabel_router
from .sentimen.router import router as sentimen_router


def create_app(docs_enabled: bool = False) -> FastAPI:
    # Service internal: Swagger mati kecuali DOCS_ENABLED=true (hanya untuk lokal).
    # Endpoint tetap butuh X-Internal-Secret walaupun Swagger menyala.
    app = FastAPI(
        title="macymoo AI",
        description="MooLabel dan MooBot. Isi header X-Internal-Secret di tiap endpoint (kecuali /v1/health).",
        docs_url="/docs" if docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )
    # Bawaan FastAPI mengembalikan nilai yang gagal divalidasi, yaitu sampai 500 karakter pesan pelanggan.
    @app.exception_handler(RequestValidationError)
    async def input_tidak_valid(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": "Permintaan tidak valid"})

    # Semua endpoint di bawah /v1 sesuai kontrak (KF 9.8, docs/openapi.yaml di macymoo-fs)
    app.include_router(health_router, prefix="/v1")
    app.include_router(moobot_router, prefix="/v1")
    app.include_router(moolabel_router, prefix="/v1")
    app.include_router(sentimen_router, prefix="/v1")
    return app


app = create_app(settings.docs_enabled)
