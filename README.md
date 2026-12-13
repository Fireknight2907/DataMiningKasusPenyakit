# Pengelompokan Jenis Penyakit Berdasarkan Provinsi (Algoritma K-Means)

Aplikasi web sederhana berbasis **Python (Flask + NumPy)** untuk proyek mata kuliah **Data Mining**, Program Studi Teknik Informatika, Universitas Katolik De La Salle Manado (2026).

## Kelompok 5
- **Edrick Reynald Kowijaya** — `24013069`
- **Miracle Evan Ponto** — `24013045`
- **Jason Mononimbar** — `24013044`

## Struktur File
```text
Proyek/
├── app.py                           # Server Flask utama (siap lokal & Vercel)
├── requirements.txt                 # Flask, numpy, openpyxl
├── data/
│   └── kasus_penyakit_bps_2025.csv  # Dataset BPS 2025 (38 provinsi, 6 indikator)
├── src/
│   ├── preprocessing.py             # Imputasi (Median/Mean) & normalisasi (StandardScaler/MinMaxScaler)
│   └── clustering.py                # K-Means, Metode Elbow, Hierarchical (Ward), Silhouette Score, & PCA 2D
├── templates/
│   └── index.html                   # Tampilan web 4 tab sederhana
└── static/
    ├── style.css
    └── app.js
```

## Cara Menjalankan Lokal
```powershell
.\.venv\Scripts\python.exe app.py
```
Buka di browser: http://localhost:3001
