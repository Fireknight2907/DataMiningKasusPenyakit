# Implementasi Algoritma K-Means untuk Pengelompokan Jenis Penyakit Berdasarkan Provinsi Untuk Prioritas Program Kesehatan

Aplikasi web berbasis **Python (Flask + NumPy)** yang siap dideploy di **Vercel** maupun dijalankan secara lokal, untuk proyek akhir mata kuliah **Data Mining**, Program Studi Teknik Informatika, Fakultas Teknik, Universitas Katolik De La Salle Manado (2026).

## Anggota Kelompok 5
- **Edrick Reynald Kowijaya** — `24013069`
- **Miracle Evan Ponto** — `24013045`
- **Jason Mononimbar** — `24013044`

## Struktur Proyek
```text
Proyek/
├── app.py                           # Backend Python Flask (top-level `app` untuk Vercel & lokal)
├── requirements.txt                 # Dependensi ringan (Flask, NumPy, openpyxl) — kompatibel Vercel
├── README.md                        # Dokumentasi proyek & panduan menjalankan
├── data/
│   └── kasus_penyakit_bps_2025.csv  # Dataset resmi BPS 2025 (38 provinsi, 6 indikator)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py             # Parsing nilai '—', kualitas data, imputasi (Median/Mean), normalisasi
│   ├── clustering.py                # K-Means++, Elbow, Hierarchical (Euclidean + Ward), Silhouette, ARI, PCA, Dendrogram
│   ├── priority.py                  # Pemeringkatan prioritas wilayah & rekomendasi program kesehatan
│   └── geo_coords.py                # Koordinat geografis 38 provinsi Indonesia (termasuk 4 DOB Papua)
├── templates/
│   └── index.html                   # Halaman utama dashboard interaktif 6 tab
└── static/
    ├── style.css                    # Desain dashboard responsif modern
    └── app.js                       # Komunikasi API Python & visualisasi Plotly.js
```

## Fitur Utama (Sesuai Bab III Proposal)
1. **Eksplorasi Dataset & Kualitas Data (EDA):** Dataset sekunder BPS 2025 (38 provinsi) atau unggah file `.csv`/`.xlsx` sendiri, tabel ringkasan kualitas data otomatis (missing value, duplikat, noise, outlier IQR), statistik deskriptif, dan boxplot interaktif.
2. **Pra-pemrosesan Data:** Imputasi nilai kosong (`—`) dengan **Median** atau **Mean** (disorot warna kuning) serta normalisasi **StandardScaler** atau **MinMaxScaler**.
3. **Penentuan Nilai `k` Optimal:** Kurva **Metode Elbow (Inertia/WCSS)** dan **Silhouette Score** pada rentang `k = 2` hingga `k = 10` beserta rekomendasi otomatis.
4. **Hasil Clustering K-Means:** Peta interaktif **38 provinsi Indonesia**, scatter plot **PCA 2D** dengan centroid, **Radar Chart**, **Heatmap Z-Score**, **Silhouette Plot**, serta tombol **Unduh Hasil (.csv)**.
5. **Pembanding Hierarchical Clustering:** Perbandingan langsung **K-Means** vs **Hierarchical Agglomerative (Euclidean Distance + Ward Linkage)** berdasarkan **Silhouette Score**, **Processing Time (ms)**, **Adjusted Rand Index (ARI)**, dan **Dendrogram 38 provinsi**.
6. **Prioritas Program Kesehatan:** Kartu rekomendasi kebijakan per cluster (memperhitungkan arah risiko terbalik pada *Angka Keberhasilan Pengobatan TBC*) serta fitur inspeksi detail per provinsi.

## Cara Menjalankan Secara Lokal
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```
Lalu buka http://localhost:3001 di browser.

## Deployment di Vercel
Repository ini sudah mengekspor variabel top-level `app` pada `app.py` dengan dependensi Python ringan (`Flask`, `numpy`, `openpyxl`), sehingga dapat langsung dideploy melalui **Vercel** dengan menghubungkan repository GitHub ini.
