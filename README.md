# MusiMap: Pemetaan Preferensi Musik dengan Gaussian Naive Bayes

- `musimap.py`: program utama dan evaluasi (Google Colab).
- `uji_manual.py`: pemeriksaan kasus uji (8 data latih, 2 fitur).

## Cara menjalankan
1. Buat notebook di Google Colab.
2. Tempel isi `musimap.py` ke satu sel, lalu jalankan. Dataset diunduh otomatis lewat kagglehub.
3. Masukkan satu atau beberapa judul lagu, dipisah koma (contoh: I'm Yours).
4. Tempel `uji_manual.py` ke sel lain untuk kasus uji.

Pembagian data 80:20 stratified, random seed 42. Pengujian ulang memakai seed 0-9.
