#!/usr/bin/env python3
"""Bangkitkan PDF contoh untuk korpus (memerlukan `reportlab`).

Hasilnya deterministik: isi yang sama menghasilkan byte yang sama, sehingga
membangun ulang PDF tidak memicu ingest ulang.
"""

from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, Preformatted, SimpleDocTemplate

OUTPUT = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "corpus_sample"
    / "07_python_performance_guide.pdf"
)
TITLE = "Panduan Performa Python"

BODY = ParagraphStyle(
    "body", fontName="Helvetica", fontSize=11, leading=16, spaceAfter=9, alignment=TA_LEFT
)
H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=20, leading=26, spaceAfter=12)
H2 = ParagraphStyle(
    "h2", fontName="Helvetica-Bold", fontSize=14, leading=19, spaceBefore=8, spaceAfter=6
)
CODE = ParagraphStyle(
    "code", fontName="Courier", fontSize=9.5, leading=13, leftIndent=10, spaceAfter=10
)

# Setiap daftar dalam PAGES menjadi satu halaman PDF.
PAGES: list[list[tuple[str, str]]] = [
    [
        ("h1", TITLE),
        (
            "p",
            "Mengoptimalkan kode tanpa mengukur lebih dulu sering membuang waktu. Bagian yang "
            "terasa lambat belum tentu menjadi penyebab utama, dan kode yang dipercepat mungkin "
            "hanya menyumbang sebagian kecil dari total waktu. Panduan ini mengikuti urutan "
            "kerja yang aman: ukur, temukan titik panas, perbaiki satu hal, lalu ukur kembali.",
        ),
        ("h2", "Mengukur dengan Profiler"),
        (
            "p",
            "Modul timeit cocok untuk membandingkan potongan kode kecil. Modul ini menjalankan "
            "kode berkali-kali dan secara bawaan mematikan garbage collector selama pengukuran. "
            "Untuk program utuh, gunakan cProfile yang mencatat jumlah pemanggilan dan waktu "
            "setiap fungsi.",
        ),
        ("code", "python -m timeit \"sum(range(1000))\"\npython -m cProfile -s cumtime app.py"),
        (
            "p",
            "Kolom tottime menunjukkan waktu di dalam fungsi itu sendiri, sedangkan cumtime "
            "mencakup semua fungsi yang dipanggilnya. Mulailah dari cumtime untuk menemukan "
            "jalur yang mahal, lalu lihat tottime untuk menemukan fungsi yang benar-benar "
            "bekerja berat. cProfile menambah beban pada setiap pemanggilan fungsi, sehingga "
            "angkanya dipakai untuk membandingkan, bukan sebagai waktu sebenarnya.",
        ),
        (
            "p",
            "Hukum Amdahl memberi batas harapan. Jika sebuah fungsi hanya memakan 10 persen dari "
            "total waktu, membuatnya secepat apa pun tidak akan mempercepat program lebih dari "
            "sekitar 11 persen. Karena itu, kerjakan bagian terbesar lebih dulu.",
        ),
    ],
    [
        ("h2", "Memilih Struktur Data"),
        (
            "p",
            "Pilihan struktur data sering memberi dampak lebih besar daripada trik penulisan "
            "kode. Memeriksa keanggotaan dengan operator in pada list memerlukan waktu O(n) "
            "karena elemen diperiksa satu per satu. Pada set dan dict, pemeriksaan yang sama "
            "rata-rata berjalan dalam waktu O(1) karena memakai tabel hash.",
        ),
        (
            "p",
            "Menghapus elemen pertama dengan list.pop(0) juga O(n), sebab semua elemen sesudahnya "
            "harus digeser. Gunakan collections.deque untuk antrean, karena popleft dan append "
            "keduanya O(1). Untuk mengambil beberapa nilai terkecil secara berulang, heapq lebih "
            "tepat daripada mengurutkan seluruh list setiap kali.",
        ),
        ("h2", "Menyusun String dan Generator"),
        (
            "p",
            "Menyambung string dengan operator tambah di dalam loop dapat menyalin isi yang sama "
            "berulang kali. Kumpulkan potongan dalam list, lalu satukan dengan metode join. "
            "Generator menghasilkan nilai satu per satu sehingga hemat memori ketika membaca file "
            "besar. Kekurangannya, generator hanya dapat dilalui satu kali.",
        ),
        (
            "code",
            "def baris_error(path):\n"
            "    with open(path, encoding=\"utf-8\") as file:\n"
            "        for baris in file:\n"
            "            if \"ERROR\" in baris:\n"
            "                yield baris",
        ),
        ("h2", "Menyimpan Hasil Perhitungan"),
        (
            "p",
            "Dekorator functools.lru_cache menyimpan hasil fungsi untuk argumen yang sama. "
            "Fungsi yang di-cache sebaiknya murni, artinya hasilnya hanya ditentukan oleh "
            "argumen, dan semua argumennya harus hashable. Tetapkan maxsize agar cache tidak "
            "tumbuh tanpa batas pada proses yang berjalan lama.",
        ),
    ],
    [
        ("h2", "Vektorisasi dengan NumPy"),
        (
            "p",
            "Loop Python membayar biaya interpreter pada setiap langkah. NumPy memindahkan loop "
            "itu ke kode C yang bekerja pada blok memori bertipe seragam. Cara ini disebut "
            "vektorisasi dan sering puluhan kali lebih cepat untuk array besar. Pada array yang "
            "sangat kecil, biaya pemanggilan NumPy justru dapat melebihi keuntungannya.",
        ),
        (
            "code",
            "# Loop Python\n"
            "total = 0.0\n"
            "for x, y in zip(a, b):\n"
            "    total += x * y\n\n"
            "# Vektorisasi\n"
            "total = np.dot(a, b)",
        ),
        (
            "p",
            "Broadcasting memungkinkan operasi antara array berbentuk berbeda tanpa menyalin data "
            "secara manual. Dimensi dibandingkan dari kanan, dan dua dimensi dianggap cocok bila "
            "ukurannya sama atau salah satunya bernilai 1. Mengurangi rata-rata kolom dari sebuah "
            "matriks adalah contoh yang paling sering dijumpai.",
        ),
        (
            "p",
            "Slicing biasa menghasilkan view yang berbagi memori dengan array asal, sehingga "
            "mengubah view ikut mengubah data asli. Fancy indexing dengan daftar indeks atau "
            "mask boolean menghasilkan salinan. Memilih float32 alih-alih float64 memotong "
            "pemakaian memori menjadi separuh dengan konsekuensi ketelitian yang lebih rendah.",
        ),
    ],
    [
        ("h2", "Konkurensi dan GIL"),
        (
            "p",
            "Pada build CPython standar, Global Interpreter Lock (GIL) hanya mengizinkan satu "
            "thread menjalankan bytecode Python pada satu waktu. Karena itu threading tidak "
            "mempercepat perhitungan murni Python. Threading tetap berguna untuk pekerjaan yang "
            "banyak menunggu, seperti permintaan jaringan dan pembacaan file, karena GIL dilepas "
            "selama menunggu.",
        ),
        (
            "p",
            "Untuk pekerjaan yang berat di CPU, gunakan multiprocessing atau "
            "ProcessPoolExecutor. Setiap proses memiliki interpreter sendiri, tetapi data harus "
            "dikirim antarproses melalui pickle sehingga objek besar menjadi mahal. Modul asyncio "
            "cocok untuk ribuan koneksi bersamaan dalam satu thread, selama tidak ada fungsi yang "
            "memblokir event loop.",
        ),
        ("h2", "Daftar Periksa Sebelum Selesai"),
        (
            "p",
            "Pastikan unit test tetap lulus setelah optimasi, karena kode cepat yang salah tidak "
            "berguna. Catat angka sebelum dan sesudah pada mesin yang sama dengan data yang "
            "mewakili kondisi nyata. Jika peningkatannya kecil tetapi kode menjadi sulit dibaca, "
            "kembalikan ke versi yang lebih sederhana.",
        ),
    ],
]


def build(output: Path = OUTPUT) -> Path:
    makers = {
        "h1": lambda t: Paragraph(t, H1),
        "h2": lambda t: Paragraph(t, H2),
        "p": lambda t: Paragraph(t, BODY),
        "code": lambda t: Preformatted(t, CODE),
    }
    story = []
    for index, page in enumerate(PAGES):
        if index:
            story.append(PageBreak())
        story.extend(makers[kind](text) for kind, text in page)

    document = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=24 * mm,
        rightMargin=24 * mm,
        topMargin=24 * mm,
        bottomMargin=24 * mm,
        title=TITLE,
        author="TraceRAG",
        invariant=1,  # tanpa stempel waktu, agar hash file stabil
    )
    document.build(story)
    return output


if __name__ == "__main__":
    print(build(Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT))
