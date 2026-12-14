# Pengelompokan Jenis Penyakit Berdasarkan Provinsi (Algoritma K-Means)

Aplikasi web berbasis **Python (Flask + NumPy)** dengan struktur terpisah antara **Backend** dan **Frontend (Interface)** untuk proyek mata kuliah **Data Mining**, Program Studi Teknik Informatika, Universitas Katolik De La Salle Manado (2026).

## Kelompok 5
- **Edrick Reynald Kowijaya** — `24013069`
- **Miracle Evan Ponto** — `24013045`
- **Jason Mononimbar** — `24013044`

## Struktur Folder (Backend & Frontend Terpisah)
```text
Proyek/
├── app.py                              # Entry point utama (untuk lokal & Vercel)
├── requirements.txt                    # Dependensi Python (Flask, numpy, openpyxl)
├── backend/                            # FOLDER BACKEND (Server API & Data Mining)
│   ├── __init__.py
│   ├── server.py                       # Server Flask & endpoint (/api/analyze, /api/default-dataset)
│   ├── preprocessing.py                # Parsing CSV/Excel, imputasi (Median/Mean), & normalisasi (Standard/MinMax)
│   ├── clustering.py                   # K-Means++, Inertia, Metode Elbow, Hierarchical (Ward), Silhouette, & PCA 2D
│   └── data/
│       └── kasus_penyakit_bps_2025.csv # Dataset bawaan BPS 2025 (38 provinsi, 6 indikator)
└── frontend/                           # FOLDER INTERFACE / FRONTEND (Tampilan Web)
    ├── index.html                      # Struktur halaman 4 tab & kontrol input (k, imputasi, scaler, upload)
    ├── style.css                       # Gaya tampilan (CSS)
    └── app.js                          # Event tombol/dropdown, fetch ke /api/analyze, & grafik Plotly
```

## Cara Menjalankan Lokal
Install dependensi (jika belum):
```powershell
pip install -r requirements.txt
```

Jalankan dari root proyek (atau langsung dari `backend/server.py`):
```powershell
python app.py
# atau:
python backend/server.py
```

Buka di browser: http://localhost:3001
