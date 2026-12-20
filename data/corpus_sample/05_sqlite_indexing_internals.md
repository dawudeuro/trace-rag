# Cara Kerja Indeks dan Transaksi SQLite

SQLite adalah mesin database relasional yang berjalan di dalam proses aplikasi. Tidak ada server terpisah, dan seluruh database disimpan dalam satu file utama. File itu dibagi menjadi page berukuran tetap. Ukuran bawaannya 4096 byte sejak versi 3.12.0.

## Tabel sebagai B-Tree

Setiap tabel biasa disimpan sebagai B-tree yang diurutkan menurut `rowid`, sebuah bilangan bulat 64-bit. Baris data berada di leaf page, sedangkan page di atasnya hanya berisi kunci dan penunjuk. Mencari satu baris berdasarkan `rowid` memerlukan waktu logaritmik karena mesin cukup menuruni pohon dari akar ke daun. Kolom yang dideklarasikan sebagai `INTEGER PRIMARY KEY` menjadi alias dari `rowid`, sehingga tidak memerlukan indeks tambahan.

## Indeks Sekunder

Indeks adalah B-tree terpisah yang berisi nilai kolom terindeks beserta `rowid` barisnya. Tanpa indeks, klausa `WHERE` pada kolom biasa memaksa SQLite membaca seluruh tabel atau melakukan full table scan. Dengan indeks, SQLite mencari nilai di pohon indeks, lalu memakai `rowid` untuk mengambil baris dari tabel.

Covering index memuat semua kolom yang dibutuhkan query. Dalam kasus ini SQLite menjawab langsung dari indeks tanpa membuka tabel sama sekali, sehingga jumlah page yang dibaca berkurang.

Pada indeks multikolom, urutan kolom sangat menentukan. Indeks pada `(doc_id, strategy)` membantu filter pada `doc_id` saja atau pada keduanya, tetapi umumnya tidak membantu filter yang hanya memakai `strategy`. Kolom dengan perbandingan sama dengan sebaiknya diletakkan sebelum kolom dengan perbandingan rentang.

Indeks tidak gratis. Setiap `INSERT`, `UPDATE`, dan `DELETE` harus ikut memperbarui indeks terkait, dan file database membesar. Buat indeks berdasarkan query yang benar-benar sering dijalankan.

## Membaca Rencana Query

Perintah `EXPLAIN QUERY PLAN` memperlihatkan strategi yang dipilih SQLite:

```sql
EXPLAIN QUERY PLAN
SELECT text FROM chunks WHERE doc_id = 7;
```

Kata `SEARCH` pada hasilnya berarti indeks atau `rowid` dipakai, sedangkan `SCAN` berarti seluruh tabel atau indeks dibaca. Perintah `ANALYZE` mengumpulkan statistik sebaran data agar query planner dapat memilih indeks yang lebih tepat.

## Transaksi ACID

Transaksi SQLite memenuhi sifat ACID. Atomicity berarti semua perubahan berhasil atau tidak ada yang berlaku. Consistency menjaga agar constraint tetap terpenuhi. Isolation memastikan transaksi lain tidak melihat perubahan yang belum selesai. Durability berarti data yang sudah di-commit bertahan walaupun listrik padam, selama mode sinkronisasi dan perangkat penyimpanan bekerja dengan benar.

Memasukkan ribuan baris satu per satu terasa lambat karena setiap `INSERT` menjadi transaksi sendiri yang harus disinkronkan ke disk. Membungkus semuanya dalam satu transaksi menghilangkan biaya itu dan sering mempercepat proses hingga puluhan kali lipat.

## Rollback Journal dan WAL

Pada mode bawaan, SQLite menyalin isi page lama ke rollback journal sebelum mengubah file utama. Jika aplikasi berhenti di tengah jalan, journal dipakai untuk mengembalikan keadaan semula.

Write-Ahead Logging (WAL) membalik cara itu: perubahan ditulis ke file `-wal`, sementara file utama belum disentuh. Pembaca tetap melihat versi lama yang konsisten, sehingga pembaca dan penulis tidak saling menghalangi. Namun, tetap hanya ada satu penulis pada satu waktu. Proses checkpoint memindahkan isi WAL ke file utama, dan secara bawaan dicoba otomatis ketika WAL mencapai 1000 page.

WAL memerlukan shared memory, sehingga tidak cocok untuk file database yang diakses beberapa komputer melalui jaringan. Jika sebuah koneksi mendapat pesan "database is locked", pengaturan `PRAGMA busy_timeout` membuatnya menunggu beberapa saat sebelum menyerah.

## Foreign Key

SQLite mendukung foreign key, tetapi penegakannya mati secara bawaan demi kompatibilitas. Aplikasi perlu menjalankan `PRAGMA foreign_keys = ON` pada setiap koneksi. Tanpa perintah ini, aturan `ON DELETE CASCADE` tidak akan berjalan dan baris anak dapat tertinggal tanpa induk.
