import asyncio
import time
from collections.abc import Sequence
from functools import lru_cache

from google import genai
from google.genai import types

from ..config import settings
from ..log import get_logger
from .prompt import build_system_prompt, bungkus_pesan

logger = get_logger("gemini")


# Widget MooBot menampilkan jawaban singkat; jawaban yang jauh lebih panjang, atau memuat tag
# internal prompt, kemungkinan hasil injeksi atau kebocoran prompt, jadi ditolak.
MAKS_BALASAN = 1200
TAG_INTERNAL = ("<konteks>", "</konteks>", "<faq>", "</faq>", "<pesan_pelanggan>", "</pesan_pelanggan>")


def _layak(text: str) -> bool:
    return len(text) <= MAKS_BALASAN and not any(tag in text.lower() for tag in TAG_INTERNAL)


class GeminiUnavailable(Exception):
    """Semua model gagal, kehabisan waktu, atau menjawab kosong."""


@lru_cache(maxsize=1)
def _client() -> genai.Client:
    return genai.Client(api_key=settings.gemini_api_key)


def _build_config(context: str, faq: Sequence = ()) -> types.GenerateContentConfig:
    kwargs = dict(
        system_instruction=build_system_prompt(context, faq),
        temperature=0.2,
        max_output_tokens=settings.gemini_max_output_tokens,
    )
    if settings.gemini_thinking_level:
        kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=settings.gemini_thinking_level.upper()
        )
    return types.GenerateContentConfig(**kwargs)


async def ask_gemini(
    message: str, context: str, faq: Sequence = (), deadline: float | None = None
) -> str:
    """Tanya Gemini dalam satu anggaran waktu total.

    Urutan: model utama dicoba moobot_primary_attempts kali (masing-masing
    maks. moobot_primary_timeout), lalu model cadangan dengan sisa waktu.
    Model utama yang sesekali menggantung biasanya cepat lagi saat diulang,
    sedangkan model cadangan sering sibuk (log production 30 Nov).
    Jawaban kosong dianggap gagal dan langsung lanjut ke model berikutnya
    (model yang sama tidak diulang).
    `deadline` dari router sudah dipotong waktu pencarian FAQ.
    """
    # Tanpa key, MooBot nonaktif (503) tetapi service tetap hidup untuk MooLabel (KF 15).
    if not settings.gemini_api_key:
        raise GeminiUnavailable()
    client = _client()
    models = [settings.gemini_model] * max(1, settings.moobot_primary_attempts)
    if settings.gemini_fallback_model:
        models.append(settings.gemini_fallback_model)
    config = _build_config(context, faq)
    contents = bungkus_pesan(message)
    if deadline is None:
        deadline = time.monotonic() + settings.moobot_total_timeout

    # Model yang tidak diulang: 429 (kuota habis) dan jawaban kosong (biasanya
    # diblokir filter, pesan yang sama diblokir lagi). Keduanya diulang pun hanya
    # menghabiskan kuota; jawaban kosong juga bisa dipicu sengaja lewat isi pesan.
    jangan_ulang = set()
    for i, model in enumerate(models):
        if model in jangan_ulang:
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        is_last = i == len(models) - 1
        budget = remaining if is_last else min(remaining, settings.moobot_primary_timeout)
        try:
            res = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model, contents=contents, config=config
                ),
                timeout=budget,
            )
        except asyncio.TimeoutError:
            logger.warning("Gemini timeout %.1fs (model=%s)", budget, model)
            continue
        except Exception as e:
            # jenis + pesan terpotong saja; traceback (exc_info) akan mencetak teks error provider utuh
            pesan = " ".join(str(e).split())[:200]
            logger.error("Gemini error (model=%s): %s: %s", model, type(e).__name__, pesan)
            if getattr(e, "code", None) == 429:
                jangan_ulang.add(model)
            continue

        text = (res.text or "").strip()
        if text and _layak(text):
            return text
        logger.warning("Gemini jawaban kosong atau tidak layak (model=%s)", model)
        jangan_ulang.add(model)

    raise GeminiUnavailable()
