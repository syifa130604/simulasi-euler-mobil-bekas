# Simulasi Penyusutan Nilai Mobil Bekas (Metode Euler)
Tugas Akhir 09 - Praktikum Pemodelan dan Simulasi


Nama: Syifa Kanita Putri G | NIM: 301240016

## Deskripsi
Simulasi numerik penyusutan nilai mobil bekas dengan model peluruhan dV/dt = -kV
memakai Metode Euler (implementasi manual, tanpa solver ODE).

## Dataset
Kaggle - Vehicle Dataset from CarDekho (Nehal Birla), file car data.csv.
Nilai = median (Selling_Price / Present_Price x 100) per usia mobil.
Waktu = usia mobil dalam tahun (tahun acuan - tahun produksi).

## Cara Menjalankan
pip install -r requirements.txt
streamlit run app.py

## Fitur
Slider k, nilai awal V0, step size h, prediksi ke depan, grafik data vs Euler,
MSE real-time, dan pencarian k paling fit.
