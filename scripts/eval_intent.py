"""Cek rute gerbang intent MooBot (tanpa Gemini): python -m scripts.eval_intent (butuh INTERNAL_SECRET)."""
import json
import pathlib

from app.moobot.router import rute_tetap, tentukan_intent
from scripts.prompt_cases import CASES

DATA = pathlib.Path(__file__).parent.parent / "data"


def baca(nama):
    return json.loads((DATA / nama).read_text(encoding="utf-8"))


variasi, uji, tambahan = baca("faq_variasi.json"), baca("faq_uji_retrieval.json"), baca("intent/uji_rute_v1.json")
SET = [  # (nama, pertanyaan, rute yang diharapkan; None = diteruskan ke RAG dan Gemini)
    ("variasi FAQ", [q for k, v in variasi.items() if k.startswith("F") for q in v], None),
    ("uji retrieval ber-FAQ", [x["q"] for x in uji if x.get("faq_id")], None),
    ("tambahan: pertanyaan sah", tambahan["sah"], None),
    ("tambahan: keluhan", tambahan["keluhan"], "keluhan"),
    ("tambahan: luar konteks", tambahan["luar"], "tolak"),
    ("uji 14: luar konteks", [q for q, _, jenis in CASES if jenis == "luar_konteks"], "tolak"),
]

for nama, daftar, harap in SET:
    salah = [(rute, q) for q in daftar if (rute := rute_tetap(q, *tentukan_intent(q))) != harap]
    print(f"{nama}: {len(daftar) - len(salah)}/{len(daftar)}")
    for rute, q in salah:
        print(f"    {rute or 'gemini'}: {q}")
