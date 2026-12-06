"""Aplikasi Web Python (Flask) untuk Vercel & Lokal.

Implementasi Algoritma K-Means untuk Pengelompokan Jenis Penyakit Berdasarkan
Provinsi Untuk Prioritas Program Kesehatan (BPS 2025) — Kelompok 5,
Teknik Informatika, Universitas Katolik De La Salle Manado (2026).
"""

from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file

from src.clustering import (
    build_dendrogram_data,
    compare_methods,
    compute_pca_projection,
    evaluate_k_range,
    run_hierarchical,
    run_kmeans,
)
from src.geo_coords import CLUSTER_PALETTE
from src.preprocessing import (
    SHORT_LABELS,
    load_dataset_from_bytes,
    load_dataset_from_path,
    preprocess_data,
)
from src.priority import INVERSE_RISK_FEATURES, analyze_cluster_priorities

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "kasus_penyakit_bps_2025.csv"

# Top-level variable `app` ini yang dideteksi otomatis oleh Vercel Python Runtime
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # Maksimal unggah file 5 MB


@app.route("/")
def index():
    """Halaman utama website dashboard Data Mining."""
    return render_template("index.html")


@app.route("/api/default-dataset")
def download_default_dataset():
    """Mengunduh file dataset resmi BPS 2025 bawaan."""
    return send_file(
        DEFAULT_DATA_PATH,
        mimetype="text/csv",
        as_attachment=True,
        download_name="kasus_penyakit_bps_2025.csv",
    )


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """Endpoint utama: menjalankan seluruh pipeline Data Mining di backend Python."""
    try:
        if request.content_type and "multipart/form-data" in request.content_type:
            imputation = request.form.get("imputation", "median").strip().lower()
            scaler = request.form.get("scaler", "standard").strip().lower()
            k_raw = request.form.get("k", "4")
            seed_raw = request.form.get("random_state", "42")
            uploaded_file = request.files.get("file")
        else:
            payload = request.get_json(silent=True) or {}
            imputation = str(payload.get("imputation", "median")).strip().lower()
            scaler = str(payload.get("scaler", "standard")).strip().lower()
            k_raw = str(payload.get("k", "4"))
            seed_raw = str(payload.get("random_state", "42"))
            uploaded_file = None

        if uploaded_file is not None and uploaded_file.filename:
            raw_bytes = uploaded_file.read()
            headers, raw_rows = load_dataset_from_bytes(raw_bytes, uploaded_file.filename)
            dataset_name = uploaded_file.filename
        else:
            headers, raw_rows = load_dataset_from_path(DEFAULT_DATA_PATH)
            dataset_name = "Dataset Resmi BPS 2025 (38 Provinsi)"

        prep = preprocess_data(
            headers=headers,
            raw_rows=raw_rows,
            imputation_method=imputation,
            scaler_method=scaler,
        )

        n_samples = len(prep.provinces)
        max_k_allowed = max(2, min(10, n_samples - 1))
        try:
            selected_k = int(k_raw)
        except ValueError:
            selected_k = 4
        selected_k = max(2, min(selected_k, max_k_allowed))

        try:
            random_state = int(seed_raw)
        except ValueError:
            random_state = 42

        # 1. Evaluasi Rentang k (Metode Elbow & Silhouette)
        eval_k_records, k_elbow, k_best_sil = evaluate_k_range(
            prep.X_scaled,
            k_min=2,
            k_max=max_k_allowed,
            random_state=random_state,
        )

        # 2. Pemodelan K-Means (Metode Usulan) & Hierarchical Ward (Pembanding)
        kmeans_res = run_kmeans(
            prep.X_scaled,
            k=selected_k,
            random_state=random_state,
        )
        hier_res = run_hierarchical(prep.X_scaled, k=selected_k)
        comparison_table, comparison_summary = compare_methods(kmeans_res, hier_res)

        # 3. Analisis Prioritas Program Kesehatan
        kmeans_provinces, cluster_means_table, kmeans_profiles, kmeans_label_map = (
            analyze_cluster_priorities(
                prep.provinces, prep.X_imputed, kmeans_res.labels, prep.feature_cols
            )
        )
        hier_provinces, _, _, _ = analyze_cluster_priorities(
            prep.provinces, prep.X_imputed, hier_res.labels, prep.feature_cols
        )

        # 4. Proyeksi PCA 2D & Data Dendrogram
        pca_km = compute_pca_projection(prep.X_scaled, kmeans_res.centroids_scaled)
        pca_hc = compute_pca_projection(prep.X_scaled, None)
        dendrogram_data = build_dendrogram_data(
            hier_res.linkage_matrix, prep.provinces, k=selected_k
        )

        # Susun data tabel imputasi (beserta penanda sel kosong) & normalisasi
        imputed_rows = []
        scaled_rows = []
        for i, prov in enumerate(prep.provinces):
            imp_row = {"province": prov, "cells": []}
            scl_row = {"province": prov, "values": []}
            for j, col in enumerate(prep.feature_cols):
                imp_row["cells"].append(
                    {
                        "col": col,
                        "value": round(float(prep.X_imputed[i, j]), 2),
                        "was_missing": bool(prep.missing_mask[i, j]),
                    }
                )
                scl_row["values"].append(round(float(prep.X_scaled[i, j]), 4))
            imputed_rows.append(imp_row)
            scaled_rows.append(scl_row)

        # Ringkasan kolom yang mengalami imputasi
        missing_per_col = prep.missing_mask.sum(axis=0)
        imputation_summary = [
            {
                "attribute": col,
                "short_label": SHORT_LABELS.get(col, col),
                "missing_count": int(missing_per_col[j]),
                "fill_value": round(prep.imputation_values[col], 2),
            }
            for j, col in enumerate(prep.feature_cols)
            if int(missing_per_col[j]) > 0
        ]

        # Data PCA 2D + Centroid terurut (1..K)
        kmeans_pca_points = [
            {
                "province": kmeans_provinces[i]["province"],
                "cluster": kmeans_provinces[i]["cluster"],
                "cluster_label": kmeans_provinces[i]["cluster_label"],
                "color": kmeans_provinces[i]["cluster_color"],
                "x": round(float(pca_km.coords_2d[i, 0]), 4),
                "y": round(float(pca_km.coords_2d[i, 1]), 4),
            }
            for i in range(n_samples)
        ]

        kmeans_pca_centroids = []
        if pca_km.centroids_2d is not None:
            for raw_idx in range(len(pca_km.centroids_2d)):
                mapped_cid = kmeans_label_map[raw_idx]
                kmeans_pca_centroids.append(
                    {
                        "cluster": mapped_cid,
                        "label": f"C{mapped_cid}",
                        "color": CLUSTER_PALETTE[(mapped_cid - 1) % len(CLUSTER_PALETTE)],
                        "x": round(float(pca_km.centroids_2d[raw_idx, 0]), 4),
                        "y": round(float(pca_km.centroids_2d[raw_idx, 1]), 4),
                    }
                )
            kmeans_pca_centroids.sort(key=lambda item: item["cluster"])

        hier_pca_points = [
            {
                "province": hier_provinces[i]["province"],
                "cluster": hier_provinces[i]["cluster"],
                "cluster_label": hier_provinces[i]["cluster_label"],
                "color": hier_provinces[i]["cluster_color"],
                "x": round(float(pca_hc.coords_2d[i, 0]), 4),
                "y": round(float(pca_hc.coords_2d[i, 1]), 4),
            }
            for i in range(n_samples)
        ]

        # Data Silhouette per provinsi untuk Silhouette Plot
        silhouette_samples_data = [
            {
                "province": kmeans_provinces[i]["province"],
                "cluster": kmeans_provinces[i]["cluster"],
                "cluster_label": kmeans_provinces[i]["cluster_label"],
                "color": kmeans_provinces[i]["cluster_color"],
                "score": round(float(kmeans_res.sample_silhouettes[i]), 4),
            }
            for i in range(n_samples)
        ]

        # Perbandingan penempatan cluster per provinsi (K-Means vs Hierarchical)
        side_by_side = [
            {
                "province": kmeans_provinces[i]["province"],
                "kmeans_cluster": kmeans_provinces[i]["cluster_label"],
                "kmeans_color": kmeans_provinces[i]["cluster_color"],
                "hier_cluster": hier_provinces[i]["cluster_label"],
                "hier_color": hier_provinces[i]["cluster_color"],
                "priority_level": kmeans_provinces[i]["priority_level"],
            }
            for i in range(n_samples)
        ]

        # Rata-rata nasional untuk inspeksi per provinsi
        national_means = {
            col: round(float(prep.X_imputed[:, j].mean()), 2)
            for j, col in enumerate(prep.feature_cols)
        }

        return jsonify(
            {
                "status": "ok",
                "meta": {
                    "dataset_name": dataset_name,
                    "province_col": prep.province_col,
                    "feature_cols": prep.feature_cols,
                    "short_labels": {
                        col: SHORT_LABELS.get(col, col) for col in prep.feature_cols
                    },
                    "inverse_risk_features": list(INVERSE_RISK_FEATURES),
                    "n_provinces": n_samples,
                    "n_features": len(prep.feature_cols),
                    "total_missing": int(prep.missing_mask.sum()),
                    "imputation_method": prep.imputation_method,
                    "scaler_method": prep.scaler_method,
                    "selected_k": selected_k,
                    "random_state": random_state,
                    "palette": CLUSTER_PALETTE,
                },
                "eda": {
                    "summary_table": prep.summary_table,
                    "raw_rows": prep.raw_rows,
                    "descriptive_stats": prep.descriptive_stats,
                    "boxplot_series": prep.boxplot_series,
                },
                "preprocessing": {
                    "imputation_summary": imputation_summary,
                    "imputed_rows": imputed_rows,
                    "scaled_rows": scaled_rows,
                },
                "elbow": {
                    "k_elbow": k_elbow,
                    "k_best_sil": k_best_sil,
                    "records": eval_k_records,
                },
                "kmeans": {
                    "k": kmeans_res.k,
                    "silhouette": round(kmeans_res.silhouette, 4),
                    "inertia": round(kmeans_res.inertia, 2),
                    "n_iter": kmeans_res.n_iter,
                    "processing_time_ms": round(kmeans_res.processing_time_ms, 3),
                    "avg_processing_time_ms": round(kmeans_res.avg_processing_time_ms, 3),
                    "provinces": kmeans_provinces,
                    "profiles": kmeans_profiles,
                    "cluster_means_table": cluster_means_table,
                    "pca": {
                        "explained_variance_pct": [
                            round(float(v * 100), 1) for v in pca_km.explained_variance_ratio
                        ],
                        "points": kmeans_pca_points,
                        "centroids": kmeans_pca_centroids,
                    },
                    "silhouette_samples": silhouette_samples_data,
                },
                "comparison": {
                    "table": comparison_table,
                    "summary": comparison_summary,
                    "dendrogram": dendrogram_data,
                    "hier_silhouette": round(hier_res.silhouette, 4),
                    "hier_pca": {
                        "explained_variance_pct": [
                            round(float(v * 100), 1) for v in pca_hc.explained_variance_ratio
                        ],
                        "points": hier_pca_points,
                    },
                    "side_by_side": side_by_side,
                },
                "priority": {
                    "profiles": kmeans_profiles,
                    "national_means": national_means,
                },
            }
        )
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3001, debug=False)
