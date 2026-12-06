"""Modul pemodelan clustering K-Means dan pembanding Hierarchical (Agglomerative).

Mengimplementasikan:
- Evaluasi jumlah cluster optimal (Metode Elbow & Silhouette Score)
- Algoritma K-Means (metode usulan)
- Algoritma Hierarchical Clustering Agglomerative dengan Euclidean Distance & Ward Linkage (pembanding)
- Pengukuran performa: Silhouette Score & Processing Time (ms)
- Proyeksi PCA 2D untuk visualisasi cluster
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage as scipy_linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score


@dataclass
class KMeansResult:
    """Hasil eksekusi algoritma K-Means."""

    k: int
    labels: np.ndarray
    centroids_scaled: np.ndarray
    inertia: float
    silhouette: float
    sample_silhouettes: np.ndarray
    n_iter: int
    processing_time_ms: float
    avg_processing_time_ms: float


@dataclass
class HierarchicalResult:
    """Hasil eksekusi algoritma Hierarchical Clustering (Agglomerative - Ward)."""

    k: int
    labels: np.ndarray
    silhouette: float
    sample_silhouettes: np.ndarray
    linkage_matrix: np.ndarray
    processing_time_ms: float
    avg_processing_time_ms: float


@dataclass
class PCAProjection:
    """Proyeksi 2 dimensi PCA untuk visualisasi persebaran provinsi dan centroid."""

    coords_2d: np.ndarray
    centroids_2d: np.ndarray | None
    explained_variance_ratio: np.ndarray


def _detect_elbow_k(k_values: list[int], inertias: list[float]) -> int:
    """Menentukan titik siku (elbow) secara geometris (jarak maksimum ke garis ujung-ke-ujung)."""
    if len(k_values) <= 2:
        return k_values[0]

    x = np.array(k_values, dtype=float)
    y = np.array(inertias, dtype=float)

    # Normalisasi kedua sumbu ke [0, 1] agar jarak tegak lurus tidak bias skala
    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-12)

    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec) + 1e-12

    distances = []
    for xi, yi in zip(x_norm, y_norm):
        point = np.array([xi, yi])
        # Jarak tegak lurus titik ke segmen garis p1-p2 di 2D
        cross_val = abs(line_vec[0] * (p1[1] - point[1]) - (p1[0] - point[0]) * line_vec[1])
        distances.append(cross_val / line_len)

    return int(k_values[int(np.argmax(distances))])


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    random_state: int = 42,
    n_init: int = 10,
) -> tuple[pd.DataFrame, int, int]:
    """Menghitung Inersia (Elbow), Silhouette Score, dan waktu proses untuk rentang nilai k."""
    max_valid_k = min(k_max, len(X_scaled) - 1)
    k_values = list(range(max(2, k_min), max_valid_k + 1))

    records = []
    for k in k_values:
        start = time.perf_counter()
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = model.fit_predict(X_scaled)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        sil = float(silhouette_score(X_scaled, labels))
        records.append(
            {
                "Jumlah Cluster (k)": k,
                "Inertia (WCSS)": float(model.inertia_),
                "Silhouette Score": sil,
                "Processing Time (ms)": elapsed_ms,
                "Iterasi": int(model.n_iter_),
            }
        )

    df_eval = pd.DataFrame(records)
    k_elbow = _detect_elbow_k(
        df_eval["Jumlah Cluster (k)"].tolist(),
        df_eval["Inertia (WCSS)"].tolist(),
    )
    k_best_sil = int(df_eval.loc[df_eval["Silhouette Score"].idxmax(), "Jumlah Cluster (k)"])
    return df_eval, k_elbow, k_best_sil


def run_kmeans(
    X_scaled: np.ndarray,
    k: int,
    random_state: int = 42,
    n_init: int = 10,
    benchmark_runs: int = 10,
) -> KMeansResult:
    """Menjalankan algoritma K-Means dan mencatat Silhouette Score serta Processing Time."""
    start = time.perf_counter()
    model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
    labels = model.fit_predict(X_scaled)
    primary_time_ms = (time.perf_counter() - start) * 1000.0

    # Pengukuran rata-rata beberapa eksekusi agar perbandingan waktu lebih stabil
    timings = [primary_time_ms]
    for _ in range(max(0, benchmark_runs - 1)):
        t0 = time.perf_counter()
        KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit_predict(X_scaled)
        timings.append((time.perf_counter() - t0) * 1000.0)

    sil = float(silhouette_score(X_scaled, labels))
    sample_sil = silhouette_samples(X_scaled, labels)

    return KMeansResult(
        k=k,
        labels=labels,
        centroids_scaled=model.cluster_centers_,
        inertia=float(model.inertia_),
        silhouette=sil,
        sample_silhouettes=sample_sil,
        n_iter=int(model.n_iter_),
        processing_time_ms=primary_time_ms,
        avg_processing_time_ms=float(np.mean(timings)),
    )


def run_hierarchical(
    X_scaled: np.ndarray,
    k: int,
    benchmark_runs: int = 10,
) -> HierarchicalResult:
    """Menjalankan metode pembanding Agglomerative Hierarchical Clustering (Euclidean + Ward)."""
    start = time.perf_counter()
    model = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
    labels = model.fit_predict(X_scaled)
    primary_time_ms = (time.perf_counter() - start) * 1000.0

    timings = [primary_time_ms]
    for _ in range(max(0, benchmark_runs - 1)):
        t0 = time.perf_counter()
        AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward").fit_predict(
            X_scaled
        )
        timings.append((time.perf_counter() - t0) * 1000.0)

    sil = float(silhouette_score(X_scaled, labels))
    sample_sil = silhouette_samples(X_scaled, labels)
    linkage_mat = scipy_linkage(X_scaled, method="ward", metric="euclidean")

    return HierarchicalResult(
        k=k,
        labels=labels,
        silhouette=sil,
        sample_silhouettes=sample_sil,
        linkage_matrix=linkage_mat,
        processing_time_ms=primary_time_ms,
        avg_processing_time_ms=float(np.mean(timings)),
    )


def compare_methods(
    kmeans_res: KMeansResult,
    hier_res: HierarchicalResult,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Membandingkan kinerja K-Means vs Hierarchical Clustering sesuai Section 3.4."""
    df_comparison = pd.DataFrame(
        [
            {
                "Metode": "K-Means (Usulan)",
                "Konfigurasi": f"k = {kmeans_res.k}, Euclidean Centroid, iterasi = {kmeans_res.n_iter}",
                "Silhouette Score": round(kmeans_res.silhouette, 4),
                "Processing Time (ms)": round(kmeans_res.processing_time_ms, 3),
                "Rata-rata 10x Run (ms)": round(kmeans_res.avg_processing_time_ms, 3),
            },
            {
                "Metode": "Hierarchical Agglomerative (Pembanding)",
                "Konfigurasi": f"k = {hier_res.k}, Euclidean Distance, Ward Linkage",
                "Silhouette Score": round(hier_res.silhouette, 4),
                "Processing Time (ms)": round(hier_res.processing_time_ms, 3),
                "Rata-rata 10x Run (ms)": round(hier_res.avg_processing_time_ms, 3),
            },
        ]
    )

    ari = float(adjusted_rand_score(kmeans_res.labels, hier_res.labels))
    sil_winner = (
        "K-Means"
        if kmeans_res.silhouette > hier_res.silhouette
        else ("Hierarchical (Ward)" if hier_res.silhouette > kmeans_res.silhouette else "Seimbang")
    )
    speed_winner = (
        "K-Means"
        if kmeans_res.avg_processing_time_ms < hier_res.avg_processing_time_ms
        else "Hierarchical (Ward)"
    )

    summary = {
        "adjusted_rand_index": ari,
        "silhouette_winner": sil_winner,
        "speed_winner": speed_winner,
        "silhouette_diff": kmeans_res.silhouette - hier_res.silhouette,
    }
    return df_comparison, summary


def compute_pca_projection(
    X_scaled: np.ndarray,
    centroids_scaled: np.ndarray | None = None,
) -> PCAProjection:
    """Memproyeksikan data berdimensi 6 ke 2 komponen utama (PCA) untuk visualisasi."""
    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(X_scaled)
    centroids_2d = pca.transform(centroids_scaled) if centroids_scaled is not None else None
    return PCAProjection(
        coords_2d=coords_2d,
        centroids_2d=centroids_2d,
        explained_variance_ratio=pca.explained_variance_ratio_,
    )
