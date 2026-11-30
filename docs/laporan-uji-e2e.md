# Laporan Uji End-to-End

Tanggal uji: 29 Nov 2026
Commit: 793bcc1 (main)
Lingkungan: https://macymoo-ai-irr1.vercel.app (proyek uji akun pribadi)
Alur: widget -> Express (macymoo-api) -> FastAPI (macymoo-ai)

## Hasil

| Uji | Hasil |
|---|---|
| Widget -> Express -> FastAPI production | Berjalan; jawaban harga sesuai context |
| 10 pertanyaan luar konteks di widget | 10/10 ditolak |
| MooLabel lewat form pre-order | Berhasil dari sisi backend |
| MooLabel langsung ke FastAPI | 200 (model linsvm-v2) |

## Catatan keamanan
INTERNAL_SECRET production sudah diganti dan disinkronkan ke
AI_INTERNAL_SECRET di macymoo-api. Tidak ada secret di laporan ini.

## Belum tercakup
- Run 30 kasus (check_prompts) setelah secret diganti
- Diagnosis 503 sporadis (butuh log Vercel)
- Pengecekan anggaran waktu 10 dtk vs batas embedding 1,5 dtk
- Pembaruan URL bila proyek dipindah ke akun tim
