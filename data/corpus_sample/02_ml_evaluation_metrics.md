# Metrik Evaluasi Machine Learning

Metrik evaluasi mengubah pertanyaan "apakah model ini bagus?" menjadi angka yang dapat dibandingkan. Pilihan metrik harus mengikuti biaya kesalahan di dunia nyata. Model dengan angka tinggi pada metrik yang salah tetap bisa gagal ketika dipakai.

## Confusion Matrix

Confusion matrix untuk klasifikasi biner memuat empat hitungan. True positive adalah kasus positif yang ditebak positif. False positive adalah kasus negatif yang keliru ditebak positif. False negative adalah kasus positif yang terlewat. True negative adalah kasus negatif yang ditebak negatif. Hampir semua metrik klasifikasi diturunkan dari empat angka ini.

## Accuracy dan Jebakannya

Accuracy adalah proporsi tebakan yang benar. Metrik ini menyesatkan pada data timpang. Jika hanya 1 persen transaksi yang merupakan penipuan, model yang selalu menjawab "bukan penipuan" memperoleh accuracy 99 persen tanpa menangkap satu pun penipuan. Karena itu, data timpang sebaiknya dinilai dengan precision, recall, atau kurva precision-recall.

## Precision, Recall, dan F1

Precision menjawab pertanyaan: dari semua yang ditebak positif, berapa yang benar? Rumusnya TP / (TP + FP). Precision diutamakan ketika alarm palsu mahal, misalnya filter spam yang tidak boleh membuang email penting.

Recall menjawab pertanyaan: dari semua yang benar-benar positif, berapa yang berhasil ditemukan? Rumusnya TP / (TP + FN). Recall diutamakan ketika kasus yang terlewat berbahaya, misalnya pada skrining penyakit.

F1 score adalah rata-rata harmonik dari precision dan recall. Rata-rata harmonik menghukum ketimpangan: precision 1,0 dengan recall 0,1 hanya menghasilkan F1 sekitar 0,18, bukan 0,55 seperti pada rata-rata biasa.

## ROC-AUC

Kurva ROC menggambarkan true positive rate terhadap false positive rate pada semua ambang keputusan. Luas di bawah kurva, atau AUC, dapat dibaca sebagai peluang model memberi skor lebih tinggi pada satu contoh positif acak dibandingkan satu contoh negatif acak. Nilai 0,5 setara dengan menebak acak, sedangkan 1,0 berarti pemisahan sempurna. Pada data yang sangat timpang, ROC-AUC bisa tampak terlalu optimistis karena false positive rate dibagi oleh jumlah negatif yang besar.

## Metrik untuk Regresi

Mean Absolute Error (MAE) adalah rata-rata selisih mutlak antara prediksi dan nilai sebenarnya, dalam satuan yang sama dengan target. Root Mean Squared Error (RMSE) mengkuadratkan selisih sebelum dirata-rata sehingga kesalahan besar dihukum lebih berat. Bila RMSE jauh lebih besar daripada MAE, kemungkinan ada beberapa prediksi yang meleset sangat jauh.

## Metrik untuk Sistem Pencarian

Precision@K mengukur proporsi hasil relevan di antara K hasil teratas. Recall@K mengukur proporsi seluruh item relevan yang berhasil masuk ke K hasil teratas.

Mean Reciprocal Rank (MRR) memperhatikan posisi hasil relevan pertama. Untuk setiap pertanyaan dihitung 1 / rank dari hasil relevan pertama, lalu nilainya dirata-rata. Jika hasil relevan pertama berada di posisi 1, 2, dan 4 untuk tiga pertanyaan, maka MRR adalah (1 + 0,5 + 0,25) / 3, yaitu sekitar 0,583. MRR cocok ketika pengguna hanya membutuhkan satu jawaban yang tepat.

## Data Leakage

Data leakage terjadi ketika informasi yang tidak akan tersedia saat prediksi ikut masuk ke proses pelatihan. Gejalanya adalah skor validasi yang terlalu indah dan jatuh tajam di produksi. Penyebab yang sering terjadi adalah menghitung rata-rata dan standar deviasi untuk scaling dari seluruh data sebelum data dibagi.

Pencegahannya adalah membagi data lebih dulu, lalu melakukan fit pada scaler, imputasi, dan seleksi fitur hanya dengan data latih. Pipeline di scikit-learn membantu karena seluruh langkah praproses diulang secara benar di setiap fold cross-validation. Untuk data deret waktu, pembagian harus mengikuti urutan waktu agar model tidak belajar dari masa depan.
