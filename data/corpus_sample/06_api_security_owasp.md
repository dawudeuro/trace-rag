# Keamanan API Web Berdasarkan Panduan OWASP

API membuka jalur langsung ke logika dan data aplikasi, sehingga setiap endpoint harus menganggap permintaan yang datang tidak dapat dipercaya. OWASP, sebuah komunitas nirlaba di bidang keamanan aplikasi, menerbitkan daftar risiko yang paling sering ditemukan dan menjadi acuan umum bagi pengembang.

## Otorisasi Tingkat Objek

Broken Object Level Authorization (BOLA) menempati urutan pertama dalam OWASP API Security Top 10 edisi 2023. Celah ini muncul ketika server memeriksa bahwa pengguna sudah login, tetapi tidak memeriksa apakah objek yang diminta memang miliknya. Penyerang cukup mengganti `/orders/1001` menjadi `/orders/1002` untuk membaca pesanan orang lain.

Perbaikannya adalah memeriksa kepemilikan di server pada setiap akses. Mengganti ID berurutan dengan UUID acak mempersulit penebakan, tetapi tidak menggantikan pemeriksaan otorisasi.

## Validasi Input

Validasi input sebaiknya memakai allowlist, yaitu mendefinisikan apa yang diizinkan, bukan mencoba mendaftar semua yang berbahaya. Periksa tipe, panjang, rentang, dan format setiap parameter. Parameter `top_k`, misalnya, dapat dibatasi pada bilangan bulat 1 sampai 20. Validasi di browser hanya membantu kenyamanan pengguna; validasi di server tetap wajib karena permintaan dapat dikirim tanpa browser.

## SQL Injection

SQL injection terjadi ketika input pengguna disambung langsung ke dalam perintah SQL sehingga data berubah menjadi instruksi. Pencegahan utamanya adalah parameterized query, yang mengirim perintah dan nilai secara terpisah:

```python
# Rentan: input menjadi bagian dari perintah
db.execute(f"SELECT * FROM users WHERE email = '{email}'")

# Aman: input selalu diperlakukan sebagai nilai
db.execute("SELECT * FROM users WHERE email = ?", (email,))
```

Nama tabel dan nama kolom tidak dapat dijadikan parameter. Jika harus dinamis, cocokkan nilainya dengan allowlist yang ditulis di kode.

## Cross-Site Scripting

Cross-Site Scripting (XSS) terjadi ketika teks dari pengguna ditampilkan sebagai HTML dan dijalankan oleh browser korban. Pencegahannya adalah melakukan escaping sesuai konteks keluaran. Di JavaScript, gunakan `textContent` alih-alih `innerHTML` untuk menampilkan teks yang tidak tepercaya.

## Autentikasi dan Kata Sandi

Kata sandi disimpan sebagai hash dengan algoritma yang sengaja dibuat lambat, seperti Argon2id atau bcrypt, lengkap dengan salt unik untuk setiap pengguna. Hash cepat seperti MD5 dan SHA-256 tidak cocok karena penyerang dapat mencoba miliaran tebakan per detik. Token akses sebaiknya berumur pendek, dan kunci API tidak boleh ditulis di kode sumber; simpan di environment variable atau secret manager.

## Rate Limiting

Rate limiting membatasi jumlah permintaan dari satu klien dalam rentang waktu tertentu. Tujuannya menahan brute force, mencegah pemborosan sumber daya, dan menjaga layanan tetap adil. Algoritma token bucket mengisi token dengan laju tetap dan mengizinkan lonjakan singkat selama token masih tersedia. Server yang menolak permintaan karena batas terlampaui mengirim status 429 Too Many Requests, dan dapat menyertakan header `Retry-After`.

## Header Keamanan

Beberapa header HTTP memberi lapisan perlindungan tambahan di browser:

- `Content-Security-Policy` membatasi asal skrip dan sumber daya yang boleh dimuat, sehingga dampak XSS berkurang.
- `Strict-Transport-Security` memerintahkan browser agar selalu memakai HTTPS.
- `X-Content-Type-Options: nosniff` mencegah browser menebak tipe konten.

CORS sering disalahpahami sebagai pelindung server. CORS sebenarnya adalah aturan browser tentang asal mana yang boleh membaca respons. Klien di luar browser tidak terikat olehnya, jadi CORS tidak menggantikan autentikasi.

## Pesan Error dan Pencatatan

Pesan error untuk pengguna harus singkat dan tidak memuat stack trace, query SQL, atau path server. Detail lengkap dicatat di log internal dengan ID permintaan agar dapat ditelusuri. Log tidak boleh berisi kata sandi, token, atau nomor kartu.
