# Arsitektur Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation adalah pola arsitektur yang menggabungkan mesin pencari dengan model bahasa. Model tidak menjawab dari ingatannya saja. Sistem lebih dulu mengambil potongan dokumen yang relevan, lalu meminta model menyusun jawaban berdasarkan potongan tersebut. Dengan cara ini pengetahuan dapat diperbarui cukup dengan mengganti dokumen, tanpa melatih ulang model.

## Dua Jalur: Indexing dan Query

Sistem RAG terdiri atas dua jalur yang berjalan pada waktu berbeda. Jalur indexing bekerja di belakang layar: dokumen dimuat, dibersihkan, dipotong menjadi chunk, diubah menjadi representasi yang bisa dicari, lalu disimpan dalam indeks. Jalur query berjalan setiap kali pengguna bertanya: pertanyaan diproses dengan cara yang sama, chunk paling relevan diambil, lalu jawaban disusun beserta sumbernya.

Pemisahan ini penting untuk diagnosis. Jika jawaban salah, periksa dulu apakah chunk yang tepat berhasil diambil. Bila chunk yang benar tidak pernah muncul, masalahnya ada pada retrieval. Bila chunk yang benar sudah ada tetapi jawabannya tetap keliru, masalahnya ada pada tahap generation.

## Chunking

Chunking adalah proses memotong dokumen menjadi bagian kecil yang dapat diambil secara mandiri. Ukuran chunk adalah kompromi. Chunk yang terlalu kecil kehilangan konteks, misalnya kalimat yang berisi kata "metode ini" tanpa menyebut metode apa. Chunk yang terlalu besar mencampur banyak topik sehingga skor relevansinya menjadi kabur dan jendela konteks model cepat penuh.

Tiga strategi yang umum dipakai adalah sebagai berikut:

- **Fixed-size**: memotong setiap sejumlah kata tetap. Sederhana dan cepat, tetapi bisa memutus kalimat di tengah.
- **Paragraph-based**: mengikuti batas paragraf dan kalimat sehingga setiap chunk mudah dibaca.
- **Recursive**: mencoba pemisah terbesar lebih dulu, seperti heading dan paragraf, lalu turun ke kalimat dan kata hanya bila potongannya masih terlalu panjang.

Overlap berarti sebagian akhir chunk sebelumnya diulang di awal chunk berikutnya. Tujuannya menjaga agar informasi yang berada tepat di perbatasan tidak terpotong. Overlap yang berlebihan memperbesar indeks dan membuat hasil pencarian penuh dengan potongan yang hampir sama.

## BM25 dan Dense Retrieval

BM25 adalah metode pencarian leksikal atau sparse retrieval. Skornya naik ketika kata dari pertanyaan sering muncul dalam dokumen, dengan efek jenuh yang diatur oleh parameter k1. Parameter b mengatur seberapa kuat dokumen panjang dikenai penalti. Kata yang langka di seluruh koleksi mendapat bobot lebih tinggi melalui inverse document frequency (IDF). BM25 unggul untuk kode error, nama fungsi, dan istilah khusus yang harus cocok persis.

Dense retrieval mengubah teks menjadi vektor embedding, lalu mengukur kedekatan makna dengan cosine similarity. Metode ini dapat menemukan dokumen yang memakai sinonim atau parafrase walaupun tidak ada kata yang sama. Kelemahannya, istilah langka atau nomor versi sering terlewat karena maknanya tidak tertangkap baik oleh embedding.

## Reciprocal Rank Fusion

Skor BM25 tidak memiliki batas atas, sedangkan cosine similarity berada di antara -1 dan 1. Kedua angka itu tidak bisa dijumlahkan begitu saja. Reciprocal Rank Fusion (RRF) menghindari masalah skala dengan hanya memakai peringkat. Setiap dokumen mendapat nilai 1 / (k + rank) dari masing-masing daftar, kemudian nilai tersebut dijumlahkan. Konstanta k yang lazim adalah 60, sesuai dengan makalah aslinya dari tahun 2009.

Dokumen yang berada di peringkat cukup baik pada kedua daftar biasanya mengalahkan dokumen yang hanya unggul di satu daftar. Sifat inilah yang membuat pencarian hybrid lebih stabil terhadap beragam gaya pertanyaan.

## Grounding dan Penolakan Jujur

Jawaban disebut grounded jika setiap klaimnya didukung oleh chunk yang diambil. Sitasi berisi nama dokumen dan nomor halaman memungkinkan pembaca memeriksa klaim itu sendiri. Ketika tidak ada chunk yang cukup relevan, sistem yang baik menolak menjawab dan mengatakan bahwa informasinya tidak ditemukan. Penolakan jujur lebih berguna daripada jawaban meyakinkan yang dikarang, atau yang biasa disebut halusinasi.
