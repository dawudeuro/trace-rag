# Dasar Reinforcement Learning

Reinforcement learning melatih agen untuk mengambil keputusan melalui interaksi dengan lingkungan. Agen tidak diberi contoh jawaban yang benar seperti pada supervised learning. Agen mencoba aksi, menerima reward, dan belajar kebijakan yang memaksimalkan total reward jangka panjang.

## Markov Decision Process

Masalah reinforcement learning biasanya dirumuskan sebagai Markov Decision Process (MDP). MDP terdiri atas himpunan state, himpunan action, peluang transisi, fungsi reward, dan discount factor. Sifat Markov menyatakan bahwa masa depan hanya bergantung pada state dan action saat ini, bukan pada seluruh riwayat sebelumnya.

Discount factor, ditulis gamma, bernilai antara 0 dan 1. Gamma mendekati 0 membuat agen mementingkan reward segera, sedangkan gamma mendekati 1 membuat agen memperhitungkan reward yang jauh di masa depan.

## Policy dan Value Function

Policy adalah aturan yang memetakan state ke action. State-value function V(s) menyatakan total reward terdiskon yang diharapkan jika agen mulai dari state s dan mengikuti policy tertentu. Action-value function Q(s, a) serupa, tetapi menghitung nilai setelah mengambil action a lebih dulu. Persamaan Bellman menghubungkan nilai sebuah state dengan reward langsung ditambah nilai terdiskon dari state berikutnya.

## Q-Learning

Q-learning memperbarui tabel nilai Q setelah setiap langkah dengan aturan berikut:

```text
Q(s, a) <- Q(s, a) + alpha * (r + gamma * max Q(s', a') - Q(s, a))
```

Alpha adalah learning rate. Bagian di dalam kurung disebut temporal difference error, yaitu selisih antara target baru dan perkiraan lama. Q-learning bersifat off-policy karena targetnya memakai action terbaik di state berikutnya, meskipun agen sebenarnya mengambil action lain untuk eksplorasi. SARSA, sebaliknya, bersifat on-policy karena memakai action yang benar-benar diambil.

## Eksplorasi dan Eksploitasi

Agen harus menyeimbangkan eksplorasi, yaitu mencoba hal baru, dengan eksploitasi, yaitu memakai pengetahuan terbaik yang dimiliki. Strategi epsilon-greedy memilih action acak dengan peluang epsilon dan action terbaik pada sisanya. Nilai epsilon umumnya dimulai tinggi lalu diturunkan perlahan. Tanpa eksplorasi yang cukup, agen dapat terjebak pada kebijakan yang lumayan tetapi bukan yang terbaik.

## Deep Q-Network

Tabel Q tidak praktis ketika jumlah state sangat besar, misalnya gambar layar permainan. Deep Q-Network (DQN) mengganti tabel dengan jaringan saraf yang memperkirakan nilai Q. Dua teknik membuat pelatihannya lebih stabil:

1. **Experience replay** menyimpan pengalaman dalam buffer dan mengambil sampel acak untuk pelatihan. Cara ini memecah korelasi antara langkah yang berurutan.
2. **Target network** adalah salinan jaringan yang diperbarui lebih jarang. Salinan ini dipakai untuk menghitung target agar sasaran pelatihan tidak terus bergerak.

DQN cenderung menaksir nilai Q terlalu tinggi karena operasi max. Double DQN mengurangi masalah itu dengan memisahkan jaringan yang memilih action dari jaringan yang menilainya.

## Policy Gradient

Metode policy gradient mengoptimalkan policy secara langsung, tanpa harus menurunkannya dari nilai Q. REINFORCE adalah contoh paling sederhana: peluang action dinaikkan jika menghasilkan return tinggi dan diturunkan jika hasilnya buruk. Metode ini cocok untuk action kontinu, seperti sudut sendi robot, tetapi gradiennya memiliki varians tinggi.

Baseline dikurangkan dari return untuk menurunkan varians tanpa menimbulkan bias. Arsitektur actor-critic memakai gagasan ini: actor memilih action, sedangkan critic memperkirakan nilai state sebagai pembanding. Proximal Policy Optimization (PPO) menambahkan pembatas agar policy baru tidak berubah terlalu jauh dari policy lama dalam satu pembaruan.

## Merancang Reward

Reward yang keliru menghasilkan perilaku yang keliru. Agen dapat menemukan celah untuk mengumpulkan reward tanpa menyelesaikan tugas yang dimaksud, gejala yang disebut reward hacking. Reward yang terlalu jarang juga menyulitkan karena agen hampir tidak pernah mendapat sinyal belajar. Reward shaping membantu dengan memberi sinyal antara, tetapi harus dirancang hati-hati agar tujuan akhirnya tidak berubah.
