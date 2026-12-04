from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # hide_input_in_errors: pesan ValidationError tidak memuat nilai secret yang salah
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    # minimal 32 karakter supaya tidak bisa ditebak; app gagal start kalau lebih pendek
    internal_secret: str = Field(min_length=32)
    # Swagger di /docs. Jangan dinyalakan di production.
    docs_enabled: bool = False
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"
    gemini_fallback_model: str = ""  # opsional, dipakai kalau model utama gagal

    # Anggaran waktu MooBot (detik). Total untuk SEMUA model, bukan per model.
    moobot_total_timeout: float = 10.0
    # Batas per percobaan model utama; sisanya untuk model cadangan.
    # Bawaan: utama 3 dtk, utama lagi 3 dtk, lalu cadangan dengan sisa waktu.
    moobot_primary_timeout: float = 3.0
    moobot_primary_attempts: int = Field(default=2, ge=1, le=3)

    # Ruang token output. Dibuat longgar supaya mode thinking tidak menghabiskannya.
    gemini_max_output_tokens: int = 1024
    # Kosong = pakai bawaan model. Nilai salah ditolak saat start.
    gemini_thinking_level: Literal["", "minimal", "low", "medium", "high"] = ""

    # RAG MooBot: FAQ terkait yang ditempel ke prompt
    rag_top_k: int = 3
    rag_min_skor_tfidf: float = 0.43  # dipilih scripts.eval_rag
    rag_min_skor_embed: float = 0.72  # dipilih scripts.eval_rag --embed
    # model embedding harus sama dengan yang dipakai saat build data/faq_vectors.json
    gemini_embed_model: str = "gemini-embedding-001"
    moobot_embed_timeout: float = 1.5

    # MooLabel: path relatif dibaca dari root repo; file dimuat hanya jika sha256-nya sama
    moolabel_model_path: str = "models/moolabel-v2.joblib"
    moolabel_model_sha256: str = "d3e13781abadbeeca35451fa952586cbc24b923f2b947ba53176d1d8b4b3cefb"

    # Intent MooBot (side quest): file dimuat hanya jika sha256-nya sama, seperti MooLabel
    intent_model_path: str = "models/intent-v1.joblib"
    intent_model_sha256: str = "8ed5304a24a331681827a7402b804ca5b9482f74acda22e968640c832c689b32"
    # keluhan diteruskan ke pemilik walau keyakinan sedang (salah teruskan murah, terlewat mahal);
    # penolakan "lainnya" tanpa Gemini butuh keyakinan tinggi. Di bawah ambang: jalur Gemini biasa.
    intent_min_keluhan: float = 0.5
    intent_min_lainnya: float = 0.7

    # Sentimen ulasan (model tambahan): sama dengan MooLabel, file dimuat hanya jika sha256-nya sama
    sentimen_model_path: str = "models/sentimen-v1.joblib"
    sentimen_model_sha256: str = "b92d5718430b135ada8bd688f3137f9c8941c8830ae72e37f9b74abae53c1f14"


settings = Settings()
