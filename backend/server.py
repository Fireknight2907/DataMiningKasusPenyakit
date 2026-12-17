"""Server Backend Python (Flask) — Clustering K-Means Kasus Penyakit Provinsi (BPS 2025).

Kelompok 5 — Teknik Informatika, Universitas Katolik De La Salle Manado (2026).

Peran file ini:
1. Menghubungkan folder tampilan (frontend/) agar bisa dibuka lewat browser.
2. Menyediakan endpoint API untuk mengunduh dataset default BPS 2025 (/api/default-dataset).
3. Menyediakan endpoint API utama (/api/analyze) untuk menjalankan pra-pemrosesan,
   Metode Elbow, K-Means, Hierarchical (Ward), dan PCA 2D lalu mengirim hasilnya dalam JSON.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_file, send_from_directory

# ==================== KONFIGURASI PATH & FOLDER ====================

# Lokasi folder backend/, folder root proyek, dan folder frontend/
BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
DEFAULT_DATA_PATH = BACKEND_DIR / "data" / "kasus_penyakit_bps_2025.csv"

# Pastikan folder root terdaftar di sys.path agar file ini tetap bisa dijalankan langsung
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.clustering import evaluate_elbow, project_pca_2d, run_hierarchical_ward, run_kmeans
from backend.preprocessing import SHORT_LABELS, load_dataset, preprocess_data

# ==================== PALET WARNA CLUSTER (CLUSTER 1 s.d. 8) ====================

CLUSTER_COLORS = [
    "#2563EB",  # Cluster 1 - Biru
    "#DC2626",  # Cluster 2 - Merah
    "#059669",  # Cluster 3 - Hijau
    "#D97706",  # Cluster 4 - Oranye
    "#7C3AED",  # Cluster 5 - Ungu
    "#0891B2",  # Cluster 6 - Cyan
    "#DB2777",  # Cluster 7 - Pink
    "#475569",  # Cluster 8 - Abu
]

# ==================== INISIALISASI APLIKASI FLASK ====================

# Hubungkan static_folder ke folder frontend/ agar style.css & app.js otomatis terlayani
app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path="",
)
# Batas maksimal ukuran file dataset yang boleh diunggah (5 MB)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


# ==================== ROUTE HALAMAN INTERFACE (FRONTEND) ====================

@app.route("/")
def index():
    """Tampilkan halaman utama aplikasi dari folder frontend/index.html."""
    return send_from_directory(FRONTEND_DIR, "index.html")


# ==================== [BLOK API UNDUH DATASET DEFAULT BPS 2025] ====================

@app.route("/api/default-dataset")
def download_default_dataset():
    """Endpoint GET: mengunduh file dataset bawaan BPS 2025 (CSV)."""
    return send_file(
        DEFAULT_DATA_PATH,
        mimetype="text/csv",
        as_attachment=True,
        download_name="kasus_penyakit_bps_2025.csv",
    )


# ==================== [BLOK API UTAMA: /api/analyze] ====================

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """Endpoint POST: terima pengaturan dari frontend, proses Data Mining, kirim hasil JSON."""
    try:
        # --- [BLOK TERIMA PARAMETER INPUT DARI FRONTEND: IMPUTASI, NORMALISASI, NILAI k, FILE] ---
        imputation = request.form.get("imputation", "median").strip().lower()
        scaler = request.form.get("scaler", "standard").strip().lower()
        k_val = int(request.form.get("k", "4"))  # Nilai k dari dropdown Jumlah Cluster (k)
        uploaded = request.files.get("file")

        # 2. Baca dataset: pakai file unggahan user jika ada, atau pakai CSV bawaan BPS 2025
        if uploaded and uploaded.filename:
            headers, raw_rows = load_dataset(uploaded.read(), uploaded.filename)
            dataset_name = uploaded.filename
        else:
            headers, raw_rows = load_dataset(DEFAULT_DATA_PATH.read_bytes(), DEFAULT_DATA_PATH.name)
            dataset_name = "BPS 2025 (38 Provinsi)"

        # 3. Jalankan pra-pemrosesan (parsing angka, imputasi missing value, dan scaling fitur)
        prep = preprocess_data(headers, raw_rows, imputation_method=imputation, scaler_method=scaler)
        provinces: list[str] = prep["provinces"]
        feature_cols: list[str] = prep["feature_cols"]
        X_imputed: np.ndarray = prep["X_imputed"]
        X_scaled: np.ndarray = prep["X_scaled"]
        missing_mask: np.ndarray = prep["missing_mask"]

        # 4. Batasi nilai k agar selalu aman (minimal 2, maksimal 8 atau jumlah provinsi - 1)
        k = max(2, min(k_val, min(8, len(provinces) - 1)))

        # --- [BLOK PEMANGGILAN ELBOW, K-MEANS, PEMBANDING HIERARCHICAL, & PCA 2D] ---
        # 5. Jalankan Metode Elbow untuk k = 2 sampai 10
        elbow_records = evaluate_elbow(X_scaled, k_min=2, k_max=min(10, len(provinces) - 1))

        # 6. Jalankan algoritma utama (K-Means), pembanding (Hierarchical Ward), & proyeksi PCA 2D
        km = run_kmeans(X_scaled, k=k, random_state=42)       # Metode Utama: K-Means
        hc = run_hierarchical_ward(X_scaled, k=k)             # Metode Pembanding: Hierarchical (Ward)
        pca = project_pca_2d(X_scaled, km["centroids"])       # Proyeksi 2D untuk Scatter Plot

        # 7. Hitung rata-rata tiap indikator penyakit per cluster (berdasarkan nilai setelah imputasi)
        cluster_means = []
        for cid in range(1, k + 1):
            mask = km["labels"] == cid
            subset = X_imputed[mask]
            cluster_means.append(
                {
                    "cluster": f"Cluster {cid}",
                    "color": CLUSTER_COLORS[(cid - 1) % len(CLUSTER_COLORS)],
                    "count": int(mask.sum()),
                    "means": [round(float(v), 2) for v in subset.mean(axis=0)],
                }
            )

        # 8. Susun daftar hasil clustering lengkap untuk setiap provinsi
        province_results = []
        for i, prov in enumerate(provinces):
            km_c = int(km["labels"][i])
            hc_c = int(hc["labels"][i])
            province_results.append(
                {
                    "province": prov,
                    "kmeans_cluster": km_c,
                    "kmeans_color": CLUSTER_COLORS[(km_c - 1) % len(CLUSTER_COLORS)],
                    "hier_cluster": hc_c,
                    "hier_color": CLUSTER_COLORS[(hc_c - 1) % len(CLUSTER_COLORS)],
                    "values": [round(float(v), 2) for v in X_imputed[i]],
                    "scaled": [round(float(v), 4) for v in X_scaled[i]],
                    "was_missing": [bool(m) for m in missing_mask[i]],
                    "pca_x": pca["coords"][i][0],
                    "pca_y": pca["coords"][i][1],
                }
            )

        # 9. Susun koordinat 2D centroid untuk penanda bintang (★) di scatter plot PCA
        centroids_2d = [
            {
                "cluster": cid,
                "label": f"C{cid}",
                "color": CLUSTER_COLORS[(cid - 1) % len(CLUSTER_COLORS)],
                "x": pca["centroids"][cid - 1][0],
                "y": pca["centroids"][cid - 1][1],
            }
            for cid in range(1, k + 1)
        ]

        # 10. Kembalikan seluruh hasil analisis ke frontend dalam format JSON
        return jsonify(
            {
                "status": "ok",
                "meta": {
                    "dataset_name": dataset_name,
                    "province_col": prep["province_col"],
                    "feature_cols": feature_cols,
                    "short_labels": [SHORT_LABELS.get(c, c) for c in feature_cols],
                    "n_provinces": len(provinces),
                    "n_features": len(feature_cols),
                    "total_missing": int(missing_mask.sum()),
                    "imputation_method": prep["imputation_method"],
                    "scaler_method": prep["scaler_method"],
                    "k": k,
                },
                "raw_rows": prep["raw_rows"],
                "summary": prep["summary"],
                "elbow": elbow_records,
                "kmeans": {
                    "k": km["k"],
                    "inertia": km["inertia"],
                    "silhouette": km["silhouette"],
                    "time_ms": km["time_ms"],
                    "n_iter": km["n_iter"],
                    "cluster_means": cluster_means,
                    "pca_variance_pct": pca["variance_pct"],
                    "centroids_2d": centroids_2d,
                },
                "hierarchical": {
                    "k": hc["k"],
                    "silhouette": hc["silhouette"],
                    "time_ms": hc["time_ms"],
                },
                "provinces": province_results,
            }
        )
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


# ==================== MENJALANKAN SERVER LOKAL ====================

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3001, debug=False)
