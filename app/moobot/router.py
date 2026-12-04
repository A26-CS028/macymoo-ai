import re
import time

from fastapi import APIRouter, Depends, HTTPException

from ..config import settings
from ..intent.model import ModelUnavailable, klasifikasi
from ..log import get_logger
from ..moolabel.preprocess import clean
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


# Penjaga gerbang intent, dicocokkan ke teks hasil clean() (tanpa tanda baca dan emoji).
# Salah menolak pertanyaan pelanggan lebih mahal daripada meneruskan ke Gemini, yang juga bisa menolak.
SAPAAN = re.compile(
    r"^(halo|hai|hi|hey|permisi|assalamu ?alaikum|selamat (pagi|siang|sore|malam)|"
    r"pagi|siang|sore|malam|makasih|terima kasih|thanks?|oke|ok|siap)( \w+){0,3}$"
)
TOPIK_USAHA = re.compile(
    r"\b(menu(nya)?|harga\w*|\w*pesan\w*|\w*order\w*|\w*bayar\w*|transfer|tf|tagih\w*|\w*lunas\w*|qris|tunai|"
    r"\w*kirim\w*|(di|peng|meng)?antar(an|kan|nya)?|ongkir\w*|ambil|porsi\w*|mackster|nutrimac|wraphoria|mac bites|macymoo|"
    r"macyourmoo|pedas\w*|saus\w*|keju|ayam|brokoli|makaroni|dp|promo|diskon|\w*batal\w*|refund|status)\b"
)
PENGANDAIAN = re.compile(r"^((kak|min) )?(kalau|kalo|klo|misal|misalnya|seandainya|andai|andaikan)\b")
PERTANYAAN = re.compile(r" (tidak|ga|gak|gk|kah|apa|kapan|berapa)( (kak|min|ya))?$")
KECEWA = re.compile(r"\b(kecewa|mengecewakan|komplain|protes|kapok|nyesel|menyesal)\b")
MIN_KATA_TOLAK = 3  # "boleh", "pagi kak", atau emoji saja terlalu pendek untuk dipastikan di luar konteks


def tentukan_intent(message: str) -> tuple[str | None, float]:
    """Intent pesan, atau (None, 0) bila model tidak bisa dipakai: MooBot jalan seperti sebelum ada intent."""
    try:
        return klasifikasi(message)
    except ModelUnavailable as e:
        logger.error("Intent tidak bisa dipakai: %s", e)
        return None, 0.0


def rute_tetap(message: str, intent: str | None, yakin: float) -> str | None:
    """"keluhan" atau "tolak" bila dijawab dengan teks tetap; None bila diteruskan ke RAG dan Gemini."""
    teks = clean(message)
    if intent == "keluhan" and yakin >= settings.intent_min_keluhan:
        # "kalau pesanan telat gimana?" atau "halal ga kak" menanyakan sesuatu, bukan mengeluh.
        # Pertanyaan yang menyebut rasa kecewa tetap diteruskan.
        if PENGANDAIAN.match(teks) or (PERTANYAAN.search(teks) and not KECEWA.search(teks)):
            return None
        return "keluhan"
    if intent == "lainnya" and yakin >= settings.intent_min_lainnya:
        if len(teks.split()) >= MIN_KATA_TOLAK and not SAPAAN.match(teks) and not TOPIK_USAHA.search(teks):
            return "tolak"
    return None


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
    rute = rute_tetap(req.message, intent, yakin)
    if rute == "keluhan":
        return ChatResponse(reply=BALAS_KELUHAN, intent=intent, escalate=True)
    if rute == "tolak":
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
