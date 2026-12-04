# Laporan ablasi fitur (training/ablasi_fitur.py) harus konsisten dengan laporan training:
# varian [produksi] adalah pipeline yang sama dengan model terpilih, jadi skornya harus sama persis.
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUKSI = "kata (1,2) + char_wb (2,5) [produksi]"


def baca(nama):
    return json.loads((ROOT / "training/reports" / nama).read_text(encoding="utf-8"))


def test_varian_produksi_moolabel_sama_dengan_linsvm_v2():
    abl = baca("ablasi_fitur.json")["moolabel"]["varian"][PRODUKSI]
    asli = baca("metrics_v2.json")["hasil"]["linsvm"]
    for k in ("C", "class_weight", "f1_macro_cv_train", "f1_macro_test"):
        assert abl[k] == asli[k], k


def test_varian_produksi_sentimen_sama_dengan_logreg_v1():
    abl = baca("ablasi_fitur.json")["sentimen"]["varian"][PRODUKSI]
    asli = baca("metrics_sentimen_v1.json")["hasil"]["logreg"]
    for k in ("C", "class_weight", "f1_macro_cv_train", "f1_macro_test_prdect", "f1_macro_test_sintetis_makanan"):
        assert abl[k] == asli[k], k


def test_semua_varian_dilaporkan():
    laporan = baca("ablasi_fitur.json")
    for bagian in ("moolabel", "sentimen"):
        assert len(laporan[bagian]["varian"]) == 5
        assert PRODUKSI in laporan[bagian]["varian"]
