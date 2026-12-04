import re
import time

from fastapi import APIRouter, Depends, HTTPException

from ..config import settings
from ..intent.model import ModelUnavailable, klasifikasi
from ..log import get_logger
from ..security import verify_secret
from .gemini import GeminiUnavailable, ask_gemini
from .rag import cari_faq
from .schemas import ChatRequest, ChatResponse

logger = get_logger("moobot")

BALAS_KELUHAN = (
    "Mohon maaf atas ketidaknyamanannya. Silakan sampaikan keluhanmu langsung ke "
    "Macyourmoo lewat WhatsApp supaya segera ditindaklanjuti."
)
BALAS_LAINNYA = (
    "Maaf, MooBot hanya bisa membantu seputar menu, harga, pengiriman, pembayaran, "
    "dan aturan pemesanan macymoo."
)


# Sapaan dan terima kasih tidak ditolak oleh gerbang intent; Gemini yang membalas dengan ramah.
SAPAAN = re.compile(
    r"^\s*(halo+|hai+|hi+|hey|p|permisi|assalamu.?alaikum|selamat\s+(pagi|siang|sore|malam)|"
    r"makasih|terima\s+kasih|thanks?|oke|ok|siap)(\s+\w+){0,2}\s*[.!?]*\s*$",
    re.IGNORECASE,
)


def tentukan_intent(message: str) -> tuple[str | None, float]:
    """Intent pesan, atau (None, 0) bila model tidak bisa dipakai: MooBot jalan seperti sebelum ada intent."""
    try:
        return klasifikasi(message)
    except ModelUnavailable as e:
        logger.error("Intent tidak bisa dipakai: %s", e)
        return None, 0.0


router = APIRouter(
    prefix="/moobot",
    tags=["moobot"],
    dependencies=[Depends(verify_secret)],
)


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    # Intent dulu (milidetik): keluhan dan di luar konteks dijawab tanpa Gemini.
    # Isi pesan tidak dicatat di log, hanya intent dan keyakinannya.
    intent, yakin = tentukan_intent(req.message)
    logger.info("moobot intent=%s yakin=%s", intent, yakin)
    if intent == "keluhan" and yakin >= settings.intent_min_keluhan:
        return ChatResponse(reply=BALAS_KELUHAN, intent=intent, escalate=True)
    if intent == "lainnya" and yakin >= settings.intent_min_lainnya and not SAPAAN.match(req.message):
        return ChatResponse(reply=BALAS_LAINNYA, intent=intent)

    # satu anggaran waktu untuk pencarian FAQ dan Gemini
    deadline = time.monotonic() + settings.moobot_total_timeout
    try:
        jalur, faq = await cari_faq(req.message, deadline)
    except Exception:
        # data FAQ hilang atau rusak: jawab tanpa FAQ, sama seperti sebelum ada RAG
        logger.exception("RAG gagal, lanjut tanpa FAQ")
        jalur, faq = "tanpa", []
    logger.info("moobot rag jalur=%s faq=%s", jalur, [f.id for f in faq])
    try:
        reply = await ask_gemini(req.message, req.context, faq, deadline)
    except GeminiUnavailable:
        # Gagal, timeout, atau jawaban kosong: Express meneruskan sebagai 503
        raise HTTPException(503, "MooBot unavailable")
    return ChatResponse(reply=reply, intent=intent)
