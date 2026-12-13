"""Aplikasi Web Python (Flask) — Clustering K-Means Kasus Penyakit Provinsi (BPS 2025).

Kelompok 5 — Teknik Informatika, Universitas Katolik De La Salle Manado (2026).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

from src.clustering import evaluate_elbow, project_pca_2d, run_hierarchical_ward, run_kmeans
from src.preprocessing import SHORT_LABELS, load_dataset, preprocess_data

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "kasus_penyakit_bps_2025.csv"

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

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


@app.route("/")
def index():
    """Halaman utama aplikasi."""
    return render_template("index.html")


@app.route("/api/default-dataset")
def download_default_dataset():
    """Unduh dataset bawaan BPS 2025."""
    return send_file(
        DEFAULT_DATA_PATH,
        mimetype="text/csv",
        as_attachment=True,
        download_name="kasus_penyakit_bps_2025.csv",
    )


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """Jalankan pra-pemrosesan, Elbow, K-Means, dan pembanding Hierarchical (Ward)."""
    try:
        imputation = request.form.get("imputation", "median").strip().lower()
        scaler = request.form.get("scaler", "standard").strip().lower()
        k_val = int(request.form.get("k", "4"))
        uploaded = request.files.get("file")

        if uploaded and uploaded.filename:
            headers, raw_rows = load_dataset(uploaded.read(), uploaded.filename)
            dataset_name = uploaded.filename
        else:
            headers, raw_rows = load_dataset(DEFAULT_DATA_PATH.read_bytes(), DEFAULT_DATA_PATH.name)
            dataset_name = "BPS 2025 (38 Provinsi)"

        prep = preprocess_data(headers, raw_rows, imputation_method=imputation, scaler_method=scaler)
        provinces: list[str] = prep["provinces"]
        feature_cols: list[str] = prep["feature_cols"]
        X_imputed: np.ndarray = prep["X_imputed"]
        X_scaled: np.ndarray = prep["X_scaled"]
        missing_mask: np.ndarray = prep["missing_mask"]

        k = max(2, min(k_val, min(8, len(provinces) - 1)))

        # 1. Metode Elbow (k = 2..10)
        elbow_records = evaluate_elbow(X_scaled, k_min=2, k_max=min(10, len(provinces) - 1))

        # 2. Algoritma Utama (K-Means) & Pembanding (Hierarchical Ward)
        km = run_kmeans(X_scaled, k=k, random_state=42)
        hc = run_hierarchical_ward(X_scaled, k=k)
        pca = project_pca_2d(X_scaled, km["centroids"])

        # 3. Rata-rata fitur tiap cluster (K-Means)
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

        # 4. Daftar hasil tiap provinsi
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


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3001, debug=False)
