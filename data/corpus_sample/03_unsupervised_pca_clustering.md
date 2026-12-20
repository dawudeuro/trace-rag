# Unsupervised Learning: Clustering dan PCA

Unsupervised learning mencari struktur pada data yang tidak memiliki label. Dua tugas utamanya adalah clustering, yaitu mengelompokkan data yang mirip, dan reduksi dimensi, yaitu meringkas banyak fitur menjadi sedikit fitur yang tetap informatif.

## K-Means

K-Means membagi data menjadi k kelompok dengan mengulang dua langkah. Pertama, setiap titik dimasukkan ke centroid terdekat. Kedua, setiap centroid dipindahkan ke rata-rata titik anggotanya. Proses berhenti ketika keanggotaan tidak lagi berubah atau batas iterasi tercapai. Tujuannya meminimalkan inertia, yaitu jumlah kuadrat jarak setiap titik ke centroid kelompoknya.

Hasil K-Means bergantung pada posisi awal centroid. Inisialisasi k-means++ menyebar centroid awal agar saling berjauhan, sedangkan parameter `n_init` menjalankan algoritma beberapa kali dan menyimpan hasil dengan inertia terendah.

K-Means mengasumsikan kelompok berbentuk kurang lebih bulat dengan ukuran serupa. Algoritma ini kesulitan pada kelompok berbentuk bulan sabit dan sensitif terhadap outlier, karena satu titik ekstrem dapat menarik centroid menjauh.

## Memilih Jumlah Kelompok

Metode elbow menggambar inertia untuk berbagai nilai k dan mencari titik ketika penurunannya mulai melandai. Inertia selalu cenderung turun saat k bertambah, sehingga nilai terkecil bukan jawaban yang tepat.

Silhouette score membandingkan jarak rata-rata sebuah titik ke anggota kelompoknya sendiri dengan jaraknya ke kelompok tetangga terdekat. Nilainya antara -1 dan 1. Nilai mendekati 1 berarti titik berada di kelompok yang tepat, nilai sekitar 0 berarti titik berada di perbatasan, dan nilai negatif menandakan kemungkinan salah kelompok.

## DBSCAN

DBSCAN mengelompokkan titik berdasarkan kepadatan. Parameter `eps` menentukan radius tetangga, sedangkan `min_samples` menentukan jumlah tetangga minimum agar sebuah titik dianggap sebagai core point. Titik yang tidak terjangkau dari core point mana pun diberi label -1 sebagai noise.

Kelebihan DBSCAN adalah jumlah kelompok tidak perlu ditentukan di awal, bentuk kelompok boleh tidak beraturan, dan outlier dikenali secara eksplisit. Kelemahannya muncul ketika kepadatan antarkelompok sangat berbeda, karena satu nilai `eps` tidak cocok untuk semuanya.

## Principal Component Analysis

Principal Component Analysis (PCA) mencari arah baru yang saling tegak lurus dan menangkap varians terbesar dari data. Komponen pertama menjelaskan varians paling banyak, komponen kedua menjelaskan varians terbesar yang tersisa, dan seterusnya. Secara matematis, arah tersebut adalah eigenvector dari matriks kovarians dan biasanya dihitung melalui Singular Value Decomposition (SVD).

Atribut `explained_variance_ratio_` menunjukkan porsi varians yang dijelaskan setiap komponen. Praktik yang umum adalah memilih jumlah komponen yang secara kumulatif menjelaskan sekitar 90 sampai 95 persen varians. Untuk visualisasi, dua komponen pertama sering digambar sebagai peta 2D. Jika dua komponen itu hanya menjelaskan sebagian kecil varians, jarak antartitik pada peta harus dibaca dengan hati-hati.

PCA hanya menangkap hubungan linear. Untuk struktur yang melengkung, metode seperti t-SNE atau UMAP sering memberi gambar yang lebih jelas, tetapi jarak antarkelompok pada hasil t-SNE tidak boleh ditafsirkan secara harfiah.

## Pentingnya Scaling

K-Means, DBSCAN, dan PCA sama-sama dipengaruhi oleh skala fitur. Jika pendapatan bernilai jutaan sedangkan usia bernilai puluhan, jarak akan didominasi pendapatan. StandardScaler mengubah setiap fitur agar memiliki rata-rata 0 dan standar deviasi 1 sehingga semua fitur berperan seimbang.

## PCA Sebelum Clustering

Pada data berdimensi tinggi, jarak antartitik cenderung menjadi hampir sama, gejala yang dikenal sebagai curse of dimensionality. Menjalankan PCA sebelum K-Means dapat mengurangi noise dan mempercepat perhitungan. Evaluasi hasilnya dengan silhouette score dan dengan memeriksa contoh anggota setiap kelompok, sebab kelompok yang rapi secara angka belum tentu bermakna.
