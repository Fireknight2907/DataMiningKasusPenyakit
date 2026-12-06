"""Modul pemodelan clustering K-Means dan Hierarchical Agglomerative (Python + NumPy).

Diimplementasikan langsung dengan Python dan NumPy sehingga ringan (<60 MB)
untuk deployment serverless di Vercel namun secara matematis setara dengan
scikit-learn & scipy:
- K-Means dengan inisialisasi K-Means++ dan iterasi Lloyd (n_init=10)
- Evaluasi Metode Elbow (WCSS) & Silhouette Score untuk rentang nilai k
- Pembanding Hierarchical Clustering (Agglomerative — Euclidean Distance & Ward Linkage)
- Perhitungan Dendrogram untuk visualisasi pohon hierarki 38 provinsi
- Evaluasi Silhouette Score, Processing Time (ms), Adjusted Rand Index (ARI), & PCA 2D
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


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
    """Hasil eksekusi Hierarchical Clustering (Agglomerative — Euclidean + Ward)."""

    k: int
    labels: np.ndarray
    silhouette: float
    sample_silhouettes: np.ndarray
    linkage_matrix: np.ndarray
    processing_time_ms: float
    avg_processing_time_ms: float


@dataclass
class PCAProjection:
    """Proyeksi 2 dimensi PCA (SVD) untuk visualisasi scatter plot."""

    coords_2d: np.ndarray
    centroids_2d: np.ndarray | None
    explained_variance_ratio: np.ndarray


def _pairwise_euclidean(X: np.ndarray) -> np.ndarray:
    """Menghitung matriks jarak Euclidean antar semua pasangan baris."""
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def compute_silhouette_samples(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Menghitung koefisien Silhouette untuk setiap titik data (standar Rousseeuw 1987)."""
    n_samples = len(X)
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= n_samples:
        return np.zeros(n_samples, dtype=float)

    dist_mat = _pairwise_euclidean(X)
    sil_vals = np.zeros(n_samples, dtype=float)

    cluster_indices = {int(c): np.where(labels == c)[0] for c in unique_labels}

    for i in range(n_samples):
        c_i = int(labels[i])
        same_idx = cluster_indices[c_i]
        if len(same_idx) <= 1:
            sil_vals[i] = 0.0
            continue

        # a(i): rata-rata jarak intra-cluster (tidak menghitung jarak ke diri sendiri)
        a_i = float(np.sum(dist_mat[i, same_idx]) / (len(same_idx) - 1))

        # b(i): rata-rata jarak minimum ke cluster tetangga terdekat
        b_i = float("inf")
        for c_other, other_idx in cluster_indices.items():
            if c_other == c_i:
                continue
            mean_dist = float(np.mean(dist_mat[i, other_idx]))
            if mean_dist < b_i:
                b_i = mean_dist

        denom = max(a_i, b_i)
        sil_vals[i] = (b_i - a_i) / denom if denom > 0 else 0.0

    return sil_vals


def compute_silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Menghitung rata-rata Silhouette Score seluruh dataset."""
    return float(np.mean(compute_silhouette_samples(X, labels)))


def compute_adjusted_rand_index(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Menghitung Adjusted Rand Index (Hubert & Arabie) antara dua hasil clustering."""
    n = len(labels_a)
    if n < 2:
        return 1.0

    classes_a, inv_a = np.unique(labels_a, return_inverse=True)
    classes_b, inv_b = np.unique(labels_b, return_inverse=True)

    contingency = np.zeros((len(classes_a), len(classes_b)), dtype=np.int64)
    np.add.at(contingency, (inv_a, inv_b), 1)

    def comb2(arr: np.ndarray | int) -> np.ndarray | int:
        return arr * (arr - 1) // 2

    sum_comb_c = int(np.sum(comb2(contingency)))
    sum_comb_a = int(np.sum(comb2(np.sum(contingency, axis=1))))
    sum_comb_b = int(np.sum(comb2(np.sum(contingency, axis=0))))
    total_comb = int(comb2(n))

    if total_comb == 0:
        return 1.0

    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_comb_c - expected) < 1e-12 else 0.0
    return float((sum_comb_c - expected) / denom)


def _kmeans_plus_plus_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Inisialisasi centroid menggunakan algoritma K-Means++."""
    n_samples, n_features = X.shape
    centroids = np.empty((k, n_features), dtype=float)

    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = X[first_idx]

    closest_dist_sq = np.sum((X - centroids[0]) ** 2, axis=1)

    for c in range(1, k):
        total_sq = float(np.sum(closest_dist_sq))
        if total_sq <= 1e-15:
            next_idx = int(rng.integers(0, n_samples))
        else:
            probs = closest_dist_sq / total_sq
            next_idx = int(rng.choice(n_samples, p=probs))
        centroids[c] = X[next_idx]
        new_dist_sq = np.sum((X - centroids[c]) ** 2, axis=1)
        closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)

    return centroids


def _fit_kmeans_once(
    X: np.ndarray,
    k: int,
    rng: np.random.Generator,
    max_iter: int = 300,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Satu kali eksekusi algoritma Lloyd K-Means dari inisialisasi K-Means++."""
    centroids = _kmeans_plus_plus_init(X, k, rng)
    labels = np.zeros(len(X), dtype=int)
    n_iter = 0

    for step in range(1, max_iter + 1):
        n_iter = step
        # Hitung jarak Euclidean kuadrat dari setiap titik ke semua centroid
        diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        new_labels = np.argmin(dist_sq, axis=1)

        new_centroids = np.empty_like(centroids)
        for c in range(k):
            members = X[new_labels == c]
            if len(members) > 0:
                new_centroids[c] = np.mean(members, axis=0)
            else:
                # Tangani cluster kosong: pilih titik dengan jarak terbesar dari centroidnya
                min_dists = np.min(dist_sq, axis=1)
                farthest = int(np.argmax(min_dists))
                new_centroids[c] = X[farthest]
                new_labels[farthest] = c

        shift = float(np.sum((new_centroids - centroids) ** 2))
        centroids = new_centroids
        labels = new_labels
        if shift <= tol:
            break

    final_diff = X - centroids[labels]
    inertia = float(np.sum(final_diff * final_diff))
    return labels, centroids, inertia, n_iter


def _fit_kmeans(
    X: np.ndarray,
    k: int,
    random_state: int = 42,
    n_init: int = 10,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Menjalankan K-Means sebanyak n_init kali dan memilih inersia (WCSS) terkecil."""
    rng = np.random.default_rng(random_state)
    best_inertia = float("inf")
    best_labels = np.zeros(len(X), dtype=int)
    best_centroids = np.zeros((k, X.shape[1]), dtype=float)
    best_iter = 0

    for _ in range(max(1, n_init)):
        labels, centroids, inertia, n_iter = _fit_kmeans_once(X, k, rng)
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centroids = centroids
            best_iter = n_iter

    return best_labels, best_centroids, best_inertia, best_iter


def _ward_linkage_and_labels(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Agglomerative Hierarchical Clustering menggunakan Euclidean Distance & Ward Linkage.

    Menghasilkan linkage_matrix (format SciPy: [id_a, id_b, ward_dist, size])
    serta array label cluster saat pohon dipotong menjadi tepat k kelompok.
    """
    n = len(X)
    # Setiap cluster aktif menyimpan: centroid, ukuran, anggota indeks asli
    active_ids: list[int] = list(range(n))
    centroids: dict[int, np.ndarray] = {i: X[i].copy() for i in range(n)}
    sizes: dict[int, int] = {i: 1 for i in range(n)}
    members: dict[int, list[int]] = {i: [i] for i in range(n)}

    # Matriks jarak Ward antar pasangan cluster aktif
    dist_cache: dict[tuple[int, int], float] = {}
    for idx_i in range(n):
        for idx_j in range(idx_i + 1, n):
            diff = centroids[idx_i] - centroids[idx_j]
            # Untuk n_A = n_B = 1: sqrt(2*1*1/2) * ||a - b|| = ||a - b||
            dist_cache[(idx_i, idx_j)] = float(np.sqrt(np.dot(diff, diff)))

    linkage_rows: list[list[float]] = []
    labels_at_k: np.ndarray | None = None

    if k >= n:
        labels_at_k = np.arange(n, dtype=int)

    next_cluster_id = n
    for _ in range(n - 1):
        # Cari pasangan cluster aktif dengan jarak Ward minimum
        best_pair = (-1, -1)
        best_dist = float("inf")
        m_active = len(active_ids)

        for i in range(m_active):
            ci = active_ids[i]
            for j in range(i + 1, m_active):
                cj = active_ids[j]
                key = (ci, cj) if ci < cj else (cj, ci)
                d = dist_cache[key]
                if d < best_dist:
                    best_dist = d
                    best_pair = (ci, cj)

        ci, cj = best_pair
        ni, nj = sizes[ci], sizes[cj]
        new_size = ni + nj
        new_centroid = (ni * centroids[ci] + nj * centroids[cj]) / new_size
        new_members = members[ci] + members[cj]

        linkage_rows.append([float(ci), float(cj), float(best_dist), float(new_size)])

        # Hapus ci & cj dari cluster aktif, masukkan cluster gabungan baru
        active_ids.remove(ci)
        active_ids.remove(cj)

        new_id = next_cluster_id
        next_cluster_id += 1
        centroids[new_id] = new_centroid
        sizes[new_id] = new_size
        members[new_id] = new_members

        # Hitung jarak Ward antara cluster baru dan setiap cluster aktif tersisa
        for other_id in active_ids:
            n_other = sizes[other_id]
            diff = new_centroid - centroids[other_id]
            sq_euclid = float(np.dot(diff, diff))
            ward_dist = float(np.sqrt((2.0 * new_size * n_other) / (new_size + n_other) * sq_euclid))
            key = (other_id, new_id) if other_id < new_id else (new_id, other_id)
            dist_cache[key] = ward_dist

        active_ids.append(new_id)

        if len(active_ids) == k and labels_at_k is None:
            labels_at_k = np.zeros(n, dtype=int)
            for lbl_idx, cid in enumerate(active_ids):
                for sample_idx in members[cid]:
                    labels_at_k[sample_idx] = lbl_idx

    if labels_at_k is None:
        labels_at_k = np.zeros(n, dtype=int)

    return np.array(linkage_rows, dtype=float), labels_at_k


def build_dendrogram_data(
    linkage_matrix: np.ndarray,
    province_names: list[str],
    k: int,
) -> dict[str, object]:
    """Membangun koordinat garis dendrogram untuk dirender di Plotly.js."""
    n = len(province_names)
    n_merges = len(linkage_matrix)

    # Urutan daun (leaf order) dengan traversal DFS kiri -> kanan
    children: dict[int, tuple[int, int]] = {}
    heights: dict[int, float] = {i: 0.0 for i in range(n)}
    for step_idx in range(n_merges):
        c1 = int(linkage_matrix[step_idx, 0])
        c2 = int(linkage_matrix[step_idx, 1])
        dist = float(linkage_matrix[step_idx, 2])
        node_id = n + step_idx
        children[node_id] = (c1, c2)
        heights[node_id] = dist

    root_id = n + n_merges - 1
    leaf_order: list[int] = []

    def dfs_leaves(node: int) -> None:
        if node < n:
            leaf_order.append(node)
        else:
            left, right = children[node]
            dfs_leaves(left)
            dfs_leaves(right)

    dfs_leaves(root_id)

    # Posisi sumbu X untuk setiap daun & node internal
    x_pos: dict[int, float] = {leaf: float(pos) for pos, leaf in enumerate(leaf_order)}
    for step_idx in range(n_merges):
        node_id = n + step_idx
        left, right = children[node_id]
        x_pos[node_id] = 0.5 * (x_pos[left] + x_pos[right])

    # Hitung batas potong (cut_height) untuk k cluster
    if 1 < k <= n_merges:
        upper_dist = float(linkage_matrix[n_merges - k + 1, 2])
        lower_dist = float(linkage_matrix[n_merges - k, 2])
        cut_height = 0.5 * (upper_dist + lower_dist)
    else:
        cut_height = 0.0

    # Tandai cabang mana yang berada di bawah garis potong (per cluster)
    # Cari root subtree tiap cluster (tepat k subtree saat cut)
    subtree_color: dict[int, int] = {}
    cluster_roots: list[int] = [root_id]
    while len(cluster_roots) < k:
        # Pecah node dengan tinggi tertinggi
        splittable = [node for node in cluster_roots if node >= n]
        if not splittable:
            break
        tallest = max(splittable, key=lambda node: heights[node])
        cluster_roots.remove(tallest)
        left, right = children[tallest]
        cluster_roots.extend([left, right])

    cluster_roots.sort(key=lambda node: x_pos[node])

    def mark_subtree(node: int, color_idx: int) -> None:
        subtree_color[node] = color_idx
        if node >= n:
            left, right = children[node]
            mark_subtree(left, color_idx)
            mark_subtree(right, color_idx)

    for c_idx, c_root in enumerate(cluster_roots, start=1):
        mark_subtree(c_root, c_idx)

    segments: list[dict[str, object]] = []
    for step_idx in range(n_merges):
        node_id = n + step_idx
        left, right = children[node_id]
        h = heights[node_id]
        xl, xr = x_pos[left], x_pos[right]
        yl, yr = heights[left], heights[right]
        group = subtree_color.get(node_id, 0)  # 0 = di atas batas potong (abu-abu)
        segments.append(
            {
                "x": [round(xl, 3), round(xl, 3), round(xr, 3), round(xr, 3)],
                "y": [round(yl, 4), round(h, 4), round(h, 4), round(yr, 4)],
                "group": group,
            }
        )

    ordered_labels = [province_names[idx] for idx in leaf_order]
    return {
        "labels": ordered_labels,
        "tickvals": list(range(n)),
        "segments": segments,
        "cut_height": round(cut_height, 4),
    }


def _detect_elbow_k(k_values: list[int], inertias: list[float]) -> int:
    """Menentukan titik siku (elbow) secara geometris (jarak maksimum ke garis ujung-ke-ujung)."""
    if len(k_values) <= 2:
        return k_values[0]

    x = np.array(k_values, dtype=float)
    y = np.array(inertias, dtype=float)

    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-12)

    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p2 - p1
    line_len = float(np.linalg.norm(line_vec)) + 1e-12

    distances = []
    for xi, yi in zip(x_norm, y_norm):
        point = np.array([xi, yi])
        cross_val = abs(line_vec[0] * (p1[1] - point[1]) - (p1[0] - point[0]) * line_vec[1])
        distances.append(cross_val / line_len)

    return int(k_values[int(np.argmax(distances))])


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    random_state: int = 42,
    n_init: int = 20,
) -> tuple[list[dict[str, object]], int, int]:
    """Evaluasi Inersia (Elbow), Silhouette Score, & Processing Time untuk rentang k."""
    max_valid_k = min(k_max, len(X_scaled) - 1)
    k_values = list(range(max(2, k_min), max_valid_k + 1))

    records: list[dict[str, object]] = []
    inertias: list[float] = []
    silhouettes: list[float] = []

    for k in k_values:
        start = time.perf_counter()
        labels, _, inertia, n_iter = _fit_kmeans(
            X_scaled, k=k, random_state=random_state, n_init=n_init
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        sil = compute_silhouette_score(X_scaled, labels)

        inertias.append(inertia)
        silhouettes.append(sil)
        records.append(
            {
                "k": k,
                "inertia": round(inertia, 2),
                "silhouette": round(sil, 4),
                "time_ms": round(elapsed_ms, 3),
                "n_iter": n_iter,
            }
        )

    k_elbow = _detect_elbow_k(k_values, inertias)
    k_best_sil = int(k_values[int(np.argmax(silhouettes))])
    return records, k_elbow, k_best_sil


def run_kmeans(
    X_scaled: np.ndarray,
    k: int,
    random_state: int = 42,
    n_init: int = 20,
    benchmark_runs: int = 10,
) -> KMeansResult:
    """Menjalankan K-Means dan mencatat Silhouette Score & Processing Time."""
    start = time.perf_counter()
    labels, centroids, inertia, n_iter = _fit_kmeans(
        X_scaled, k=k, random_state=random_state, n_init=n_init
    )
    primary_time_ms = (time.perf_counter() - start) * 1000.0

    timings = [primary_time_ms]
    for _ in range(max(0, benchmark_runs - 1)):
        t0 = time.perf_counter()
        _fit_kmeans(X_scaled, k=k, random_state=random_state, n_init=n_init)
        timings.append((time.perf_counter() - t0) * 1000.0)

    sample_sil = compute_silhouette_samples(X_scaled, labels)
    sil = float(np.mean(sample_sil))

    return KMeansResult(
        k=k,
        labels=labels,
        centroids_scaled=centroids,
        inertia=inertia,
        silhouette=sil,
        sample_silhouettes=sample_sil,
        n_iter=n_iter,
        processing_time_ms=primary_time_ms,
        avg_processing_time_ms=float(np.mean(timings)),
    )


def run_hierarchical(
    X_scaled: np.ndarray,
    k: int,
    benchmark_runs: int = 10,
) -> HierarchicalResult:
    """Menjalankan Hierarchical Agglomerative Clustering (Euclidean Distance & Ward Linkage)."""
    start = time.perf_counter()
    linkage_mat, labels = _ward_linkage_and_labels(X_scaled, k=k)
    primary_time_ms = (time.perf_counter() - start) * 1000.0

    timings = [primary_time_ms]
    for _ in range(max(0, benchmark_runs - 1)):
        t0 = time.perf_counter()
        _ward_linkage_and_labels(X_scaled, k=k)
        timings.append((time.perf_counter() - t0) * 1000.0)

    sample_sil = compute_silhouette_samples(X_scaled, labels)
    sil = float(np.mean(sample_sil))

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
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Membandingkan performa K-Means vs Hierarchical Clustering (Section 3.4)."""
    table = [
        {
            "method": "K-Means (Usulan)",
            "config": f"k = {kmeans_res.k}, Euclidean Centroid, iterasi = {kmeans_res.n_iter}",
            "silhouette": round(kmeans_res.silhouette, 4),
            "time_ms": round(kmeans_res.processing_time_ms, 3),
            "avg_time_ms": round(kmeans_res.avg_processing_time_ms, 3),
        },
        {
            "method": "Hierarchical Agglomerative (Pembanding)",
            "config": f"k = {hier_res.k}, Euclidean Distance, Ward Linkage",
            "silhouette": round(hier_res.silhouette, 4),
            "time_ms": round(hier_res.processing_time_ms, 3),
            "avg_time_ms": round(hier_res.avg_processing_time_ms, 3),
        },
    ]

    ari = compute_adjusted_rand_index(kmeans_res.labels, hier_res.labels)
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
        "adjusted_rand_index": round(ari, 4),
        "silhouette_winner": sil_winner,
        "speed_winner": speed_winner,
        "silhouette_diff": round(kmeans_res.silhouette - hier_res.silhouette, 4),
    }
    return table, summary


def compute_pca_projection(
    X_scaled: np.ndarray,
    centroids_scaled: np.ndarray | None = None,
) -> PCAProjection:
    """Proyeksi 2 dimensi menggunakan PCA berbasis SVD (identik dengan scikit-learn)."""
    mean_vec = np.mean(X_scaled, axis=0)
    X_centered = X_scaled - mean_vec
    _, s_vals, vt = np.linalg.svd(X_centered, full_matrices=False)

    # Konvensi tanda deterministik (seperti sklearn.utils.extmath.svd_flip)
    components = vt[:2].copy()
    for i in range(components.shape[0]):
        max_col = int(np.argmax(np.abs(components[i])))
        if components[i, max_col] < 0:
            components[i] *= -1.0

    coords_2d = X_centered @ components.T
    centroids_2d = (
        (centroids_scaled - mean_vec) @ components.T if centroids_scaled is not None else None
    )

    total_var = float(np.sum(s_vals * s_vals))
    if total_var > 0:
        evr = (s_vals[:2] * s_vals[:2]) / total_var
    else:
        evr = np.array([0.0, 0.0], dtype=float)

    return PCAProjection(
        coords_2d=coords_2d,
        centroids_2d=centroids_2d,
        explained_variance_ratio=evr,
    )
