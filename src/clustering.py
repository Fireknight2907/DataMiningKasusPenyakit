"""Algoritma K-Means, Metode Elbow, Pembanding Hierarchical (Ward), Silhouette Score, & PCA 2D."""

from __future__ import annotations

import time
import numpy as np


def _pairwise_euclidean(X: np.ndarray) -> np.ndarray:
    """Hitung matriks jarak Euclidean antar semua pasangan provinsi."""
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Hitung Silhouette Score rata-rata (-1 s.d. +1; mendekati 1 semakin baik)."""
    n = len(X)
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= n:
        return 0.0

    dist = _pairwise_euclidean(X)
    groups = {int(c): np.where(labels == c)[0] for c in unique}
    scores = np.zeros(n, dtype=float)

    for i in range(n):
        c_i = int(labels[i])
        same = groups[c_i]
        if len(same) <= 1:
            continue
        a_i = float(np.sum(dist[i, same]) / (len(same) - 1))
        b_i = min(float(np.mean(dist[i, idx])) for c_o, idx in groups.items() if c_o != c_i)
        denom = max(a_i, b_i)
        scores[i] = (b_i - a_i) / denom if denom > 0 else 0.0

    return float(np.mean(scores))


def _kmeans_once(X: np.ndarray, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Satu kali eksekusi K-Means dengan inisialisasi K-Means++."""
    n = len(X)
    centroids = np.empty((k, X.shape[1]), dtype=float)
    centroids[0] = X[int(rng.integers(0, n))]
    closest_sq = np.sum((X - centroids[0]) ** 2, axis=1)

    for c in range(1, k):
        total = float(np.sum(closest_sq))
        idx = int(rng.integers(0, n)) if total <= 1e-15 else int(rng.choice(n, p=closest_sq / total))
        centroids[c] = X[idx]
        closest_sq = np.minimum(closest_sq, np.sum((X - centroids[c]) ** 2, axis=1))

    labels = np.zeros(n, dtype=int)
    n_iter = 0
    for step in range(1, 301):
        n_iter = step
        dist_sq = np.sum((X[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dist_sq, axis=1)

        new_centroids = np.empty_like(centroids)
        for c in range(k):
            members = X[new_labels == c]
            if len(members) > 0:
                new_centroids[c] = np.mean(members, axis=0)
            else:
                farthest = int(np.argmax(np.min(dist_sq, axis=1)))
                new_centroids[c] = X[farthest]
                new_labels[farthest] = c

        shift = float(np.sum((new_centroids - centroids) ** 2))
        centroids, labels = new_centroids, new_labels
        if shift <= 1e-6:
            break

    inertia = float(np.sum((X - centroids[labels]) ** 2))
    return labels, centroids, inertia, n_iter


def _fit_kmeans(X: np.ndarray, k: int, random_state: int = 42, n_init: int = 20) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Jalankan K-Means beberapa kali dan ambil hasil dengan Inertia (WCSS) terkecil."""
    rng = np.random.default_rng(random_state)
    best = None
    for _ in range(n_init):
        res = _kmeans_once(X, k, rng)
        if best is None or res[2] < best[2]:
            best = res
    return best


def evaluate_elbow(X: np.ndarray, k_min: int = 2, k_max: int = 10, random_state: int = 42) -> list[dict[str, object]]:
    """Hitung Inertia (Elbow) dan Silhouette Score untuk k = 2..k_max."""
    results = []
    for k in range(k_min, min(k_max, len(X) - 1) + 1):
        t0 = time.perf_counter()
        labels, _, inertia, n_iter = _fit_kmeans(X, k, random_state=random_state)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        results.append(
            {
                "k": k,
                "inertia": round(inertia, 2),
                "silhouette": round(silhouette_score(X, labels), 4),
                "time_ms": round(elapsed_ms, 3),
                "n_iter": n_iter,
            }
        )
    return results


def run_kmeans(X: np.ndarray, k: int, random_state: int = 42) -> dict[str, object]:
    """Jalankan algoritma utama K-Means beserta evaluasi Silhouette & Processing Time."""
    t0 = time.perf_counter()
    labels, centroids, inertia, n_iter = _fit_kmeans(X, k, random_state=random_state)
    time_ms = (time.perf_counter() - t0) * 1000.0

    # Urutkan label cluster 1..k dari jumlah anggota terbanyak/terkonsisten agar rapi
    order = sorted(range(k), key=lambda c: (-int(np.sum(labels == c)), c))
    remap = {old: idx + 1 for idx, old in enumerate(order)}
    ordered_labels = np.array([remap[int(c)] for c in labels], dtype=int)
    ordered_centroids = np.array([centroids[old] for old in order], dtype=float)

    return {
        "k": k,
        "labels": ordered_labels,
        "centroids": ordered_centroids,
        "inertia": round(inertia, 2),
        "silhouette": round(silhouette_score(X, ordered_labels), 4),
        "time_ms": round(time_ms, 3),
        "n_iter": n_iter,
    }


def run_hierarchical_ward(X: np.ndarray, k: int) -> dict[str, object]:
    """Jalankan metode pembanding Hierarchical Agglomerative (Euclidean + Ward Linkage)."""
    t0 = time.perf_counter()
    n = len(X)
    active = list(range(n))
    centroids = {i: X[i].copy() for i in range(n)}
    sizes = {i: 1 for i in range(n)}
    members = {i: [i] for i in range(n)}

    dist_cache: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            diff = centroids[i] - centroids[j]
            dist_cache[(i, j)] = float(np.sqrt(np.dot(diff, diff)))

    next_id = n
    while len(active) > k:
        best_pair = (-1, -1)
        best_dist = float("inf")
        for idx_i in range(len(active)):
            ci = active[idx_i]
            for idx_j in range(idx_i + 1, len(active)):
                cj = active[idx_j]
                key = (ci, cj) if ci < cj else (cj, ci)
                d = dist_cache[key]
                if d < best_dist:
                    best_dist = d
                    best_pair = (ci, cj)

        ci, cj = best_pair
        ni, nj = sizes[ci], sizes[cj]
        new_size = ni + nj
        new_centroid = (ni * centroids[ci] + nj * centroids[cj]) / new_size

        active.remove(ci)
        active.remove(cj)
        centroids[next_id] = new_centroid
        sizes[next_id] = new_size
        members[next_id] = members[ci] + members[cj]

        for other in active:
            no = sizes[other]
            diff = new_centroid - centroids[other]
            ward_d = float(np.sqrt((2.0 * new_size * no) / (new_size + no) * float(np.dot(diff, diff))))
            key = (other, next_id) if other < next_id else (next_id, other)
            dist_cache[key] = ward_d

        active.append(next_id)
        next_id += 1

    # Urutkan label cluster 1..k berdasarkan jumlah anggota agar rapi dibaca
    active_sorted = sorted(active, key=lambda cid: -sizes[cid])
    labels = np.zeros(n, dtype=int)
    for cluster_num, cid in enumerate(active_sorted, start=1):
        for sample_idx in members[cid]:
            labels[sample_idx] = cluster_num

    time_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "k": k,
        "labels": labels,
        "silhouette": round(silhouette_score(X, labels), 4),
        "time_ms": round(time_ms, 3),
    }


def project_pca_2d(X: np.ndarray, centroids: np.ndarray | None = None) -> dict[str, object]:
    """Reduksi 6 fitur penyakit ke 2 dimensi (PCA) khusus untuk visualisasi scatter plot."""
    mean = X.mean(axis=0)
    X_c = X - mean
    _, s_vals, vt = np.linalg.svd(X_c, full_matrices=False)
    comp = vt[:2].copy()
    for i in range(2):
        if comp[i, int(np.argmax(np.abs(comp[i])))] < 0:
            comp[i] *= -1.0

    coords = X_c @ comp.T
    cent_2d = (centroids - mean) @ comp.T if centroids is not None else None
    total_var = float(np.sum(s_vals * s_vals)) or 1.0
    evr = [round(float((s_vals[i] ** 2) / total_var * 100), 1) for i in range(2)]

    return {
        "coords": [[round(float(x), 4), round(float(y), 4)] for x, y in coords],
        "centroids": [[round(float(x), 4), round(float(y), 4)] for x, y in cent_2d] if cent_2d is not None else [],
        "variance_pct": evr,
    }
