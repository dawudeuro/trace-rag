"""Tokenisasi untuk teks Indonesia dengan istilah teknis Inggris."""

from __future__ import annotations

import re
import unicodedata

# Angka desimal/versi (0.5, 3.12.0) dan identifier (lru_cache) tetap utuh. Tanda
# hubung dan titik memisahkan kata, sehingga "lru_cache" cocok dengan
# "functools.lru_cache" dan "K-Means" menjadi "k", "means".
_TOKEN = re.compile(r"\d+(?:[.,]\d+)+|[^\W_]+(?:_+[^\W_]+)*")

STOPWORDS = frozenset(
    """
    ada adalah agar akan alih antara apa apabila apakah atau bagaimana bagi bahwa banyak
    beberapa belum berapa berupa bila bisa boleh bukan cara dalam dan dapat dari daripada
    dengan di dia digunakan dilakukan dimaksud dipakai hal hanya harus hingga ia ini itu
    jadi jelaskan jika juga kah kalau kamu kami kapan karena ke kemudian kenapa kepada
    ketika kita lagi lain lalu lebih maka mana masih memakai mengapa menjadi menggunakan
    mereka merupakan misalnya namun nya oleh pada paling para perlu pun saat saja saling
    sambil sampai sangat saya sebab sebagai sebaiknya sebelum sebuah secara sedangkan
    sehingga sejak selain selalu selama seluruh semua seorang seperti serta sesuatu setelah
    setiap siapa suatu sudah supaya tanpa tapi telah tentang terhadap tersebut tetap tetapi
    tiap tidak untuk walau walaupun yaitu yakni yang
    """.split()
)


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    tokens = _TOKEN.findall(unicodedata.normalize("NFKC", text).lower())
    if remove_stopwords:
        return [t for t in tokens if t not in STOPWORDS]
    return tokens


def content_tokens(text: str) -> list[str]:
    """Token tanpa stopword."""
    return tokenize(text, remove_stopwords=True)
