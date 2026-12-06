# Implementasi Algoritma K-Means untuk Pengelompokan Jenis Penyakit Berdasarkan Provinsi Untuk Prioritas Program Kesehatan

Aplikasi web berbasis **Python (Streamlit)** untuk proyek akhir mata kuliah **Data Mining**, Program Studi Teknik Informatika, Fakultas Teknik, Universitas Katolik De La Salle Manado (2026).

## Anggota Kelompok 5
- **Edrick Reynald Kowijaya** — `24013069`
- **Miracle Evan Ponto** — `24013045`
- **Jason Mononimbar** — `24013044`

## Struktur Proyek
```text
Proyek/
├── app.py                           # Antarmuka website interaktif (Streamlit Dashboard)
├── requirements.txt                 # Daftar pustaka Python yang diperlukan
├── README.md                        # Dokumentasi & panduan menjalankan aplikasi
├── data/
│   └── kasus_penyakit_bps_2025.csv  # Dataset sekunder BPS 2025 (38 provinsi, 6 indikator)
└── src/
    ├── __init__.py
    ├── preprocessing.py             # Parsing nilai '—', ringkasan kualitas data, imputasi, normalisasi
    ├── clustering.py                # Metode Elbow, K-Means, pembanding Hierarchical (Ward), Silhouette & Processing Time
    ├── priority.py                  # Pemeringkatan prioritas cluster & rekomendasi program kesehatan
    └── visualization.py             # Grafik Matplotlib/Seaborn, Dendrogram, & Peta 38 Provinsi Indonesia (Plotly)
```

## Fitur Utama (Sesuai Bab III Proposal)
1. **Eksplorasi Dataset & Kualitas Data (EDA):**
   - Menggunakan dataset resmi BPS 2025 (*Kasus Penyakit Menurut Provinsi dan Jenis Penyakit*) untuk 38 provinsi di Indonesia, atau mendukung unggah file `.csv`/`.xlsx` baru.
   - Menghasilkan tabel ringkasan kualitas data otomatis (missing value, duplikat, noise, outlier IQR) dan visualisasi boxplot.
2. **Pra-pemrosesan Data (Pre-processing):**
   - Menangani simbol kosong BPS (`—`) melalui imputasi **Median** atau **Mean** dengan sorotan sel yang diimputasi.
   - Menormalisasi skala fitur dengan **StandardScaler** atau **MinMaxScaler**.
3. **Penentuan Nilai `k` Optimal:**
   - Grafik **Metode Elbow (Inersia/WCSS)** dan **Silhouette Score** pada rentang `k = 2` hingga `k = 10`.
4. **Clustering K-Means & Visualisasi:**
   - **Peta interaktif 38 provinsi Indonesia** (termasuk 4 provinsi pemekaran Papua).
   - Scatter plot **PCA 2D** lengkap dengan posisi centroid dan nama provinsi.
   - **Heatmap** nilai asli & Z-score per cluster, **Radar Chart**, **Silhouette Plot**, serta tombol **ekspor hasil ke CSV**.
5. **Perbandingan dengan Metode Pembanding:**
   - Membandingkan **K-Means** vs **Hierarchical Clustering (Agglomerative — Euclidean Distance & Ward Linkage)** berdasarkan **Silhouette Score** dan **Processing Time (ms)**, lengkap dengan **Dendrogram 38 provinsi**.
6. **Rekomendasi Prioritas Program Kesehatan:**
   - Mengelompokkan provinsi dari Prioritas Utama hingga Pemeliharaan berdasarkan beban penyakit (memperhitungkan arah terbalik pada *Angka Keberhasilan Pengobatan TBC*) beserta rekomendasi intervensi program spesifik dan inspeksi per provinsi.

## Cara Menjalankan (Saat Nanti Siap Dicoba Secara Lokal)
Pastikan Python 3.10+ sudah terpasang, lalu jalankan perintah berikut di terminal (PowerShell) pada folder proyek:

```powershell
# 1. (Opsional) Buat dan aktifkan virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instal seluruh library yang dibutuhkan
pip install -r requirements.txt

# 3. Jalankan website Streamlit
streamlit run app.py
```

Setelah dijalankan, aplikasi web akan terbuka di browser (biasanya di `http://localhost:8501`).
