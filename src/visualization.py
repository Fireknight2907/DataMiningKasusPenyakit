"""Modul visualisasi untuk hasil eksplorasi data, clustering, dan perbandingan metode.

Menggunakan Matplotlib & Seaborn (sesuai proposal) untuk grafik ilmiah statis
yang siap dimasukkan ke laporan, serta Plotly untuk peta interaktif 38 provinsi
Indonesia dan radar chart profil cluster.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

from src.clustering import PCAProjection
from src.preprocessing import SHORT_LABELS
from src.priority import ClusterPriorityProfile

# Palet warna konsisten untuk hingga 10 cluster
CLUSTER_PALETTE = [
    "#DC2626",  # Cluster 1 (Prioritas tertinggi - Merah)
    "#EA580C",  # Cluster 2 (Oranye)
    "#2563EB",  # Cluster 3 (Biru)
    "#059669",  # Cluster 4 (Hijau)
    "#7C3AED",  # Cluster 5 (Ungu)
    "#0891B2",  # Cluster 6 (Cyan)
    "#CA8A04",  # Cluster 7 (Kuning Gelap)
    "#DB2777",  # Cluster 8 (Pink)
    "#4F46E5",  # Cluster 9 (Indigo)
    "#475569",  # Cluster 10 (Slate)
]

# Koordinat geografis (Lintang, Bujur) untuk 38 Provinsi Indonesia (termasuk 4 DOB Papua)
PROVINCE_COORDS: dict[str, tuple[float, float]] = {
    "Aceh": (4.6951, 96.7494),
    "Sumatera Utara": (2.1154, 99.5451),
    "Sumatera Barat": (-0.7399, 100.8000),
    "Riau": (0.2933, 101.7068),
    "Jambi": (-1.6101, 103.6131),
    "Sumatera Selatan": (-3.3194, 103.9144),
    "Bengkulu": (-3.7928, 102.2608),
    "Lampung": (-4.5586, 105.4068),
    "Kepulauan Bangka Belitung": (-2.7411, 106.4406),
    "Kepulauan Riau": (0.9168, 104.4583),
    "DKI Jakarta": (-6.2088, 106.8456),
    "Jawa Barat": (-6.9175, 107.6191),
    "Jawa Tengah": (-7.1510, 110.1403),
    "DI Yogyakarta": (-7.7956, 110.3695),
    "Jawa Timur": (-7.5361, 112.2384),
    "Banten": (-6.4058, 106.0640),
    "Bali": (-8.4095, 115.1889),
    "Nusa Tenggara Barat": (-8.6529, 117.3616),
    "Nusa Tenggara Timur": (-8.6574, 121.0794),
    "Kalimantan Barat": (-0.2788, 111.4753),
    "Kalimantan Tengah": (-1.6815, 113.3824),
    "Kalimantan Selatan": (-3.0926, 115.2838),
    "Kalimantan Timur": (0.5387, 116.4194),
    "Kalimantan Utara": (3.0731, 116.0414),
    "Sulawesi Utara": (0.6247, 123.9750),
    "Sulawesi Tengah": (-1.4300, 121.4456),
    "Sulawesi Selatan": (-3.6688, 119.9741),
    "Sulawesi Tenggara": (-4.1449, 122.1746),
    "Gorontalo": (0.6999, 122.4467),
    "Sulawesi Barat": (-2.8441, 119.2321),
    "Maluku": (-3.2385, 130.1453),
    "Maluku Utara": (1.5709, 127.8088),
    "Papua Barat": (-1.3361, 133.1747),
    "Papua Barat Daya": (-0.8761, 131.2558),
    "Papua": (-2.5916, 140.6690),
    "Papua Selatan": (-7.7569, 139.6317),
    "Papua Tengah": (-3.6667, 136.1500),
    "Papua Pegunungan": (-4.0980, 138.9500),
}


def _short_label(col: str) -> str:
    return SHORT_LABELS.get(col, col)


def _cluster_color(cluster_id: int) -> str:
    return CLUSTER_PALETTE[(cluster_id - 1) % len(CLUSTER_PALETTE)]


def plot_outlier_boxplots(df_parsed: pd.DataFrame, feature_cols: list[str]) -> plt.Figure:
    """Menampilkan grid boxplot distribusi dan outlier untuk seluruh fitur penyakit."""
    sns.set_theme(style="whitegrid")
    n_cols = 3
    n_rows = int(np.ceil(len(feature_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 3.8 * n_rows))
    axes_flat = np.array(axes).reshape(-1)

    colors = ["#2563EB", "#059669", "#7C3AED", "#D97706", "#DC2626", "#0891B2"]

    for idx, col in enumerate(feature_cols):
        ax = axes_flat[idx]
        clean_vals = df_parsed[col].dropna()
        sns.boxplot(
            x=clean_vals,
            ax=ax,
            color=colors[idx % len(colors)],
            width=0.45,
            fliersize=6,
            boxprops={"alpha": 0.78},
        )
        ax.set_title(_short_label(col), fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelsize=8.5)

    for idx in range(len(feature_cols), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(
        "Distribusi Data & Deteksi Outlier per Jenis Penyakit (BPS 2025)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


def plot_elbow_and_silhouette(
    df_eval: pd.DataFrame,
    k_elbow: int,
    k_best_sil: int,
    selected_k: int,
) -> plt.Figure:
    """Menampilkan grafik Metode Elbow (Inersia) dan Silhouette Score secara berdampingan."""
    sns.set_theme(style="whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))

    k_vals = df_eval["Jumlah Cluster (k)"]
    inertias = df_eval["Inertia (WCSS)"]
    silhouettes = df_eval["Silhouette Score"]

    # Plot 1: Metode Elbow
    ax1.plot(k_vals, inertias, marker="o", linewidth=2.4, markersize=7, color="#2563EB")
    ax1.axvline(
        k_elbow,
        color="#EA580C",
        linestyle="--",
        linewidth=1.6,
        label=f"Rekomendasi Elbow (k={k_elbow})",
    )
    ax1.axvline(
        selected_k,
        color="#059669",
        linestyle=":",
        linewidth=2.0,
        label=f"k Dipilih (k={selected_k})",
    )
    for k, val in zip(k_vals, inertias):
        ax1.annotate(
            f"{val:.1f}",
            (k, val),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
            color="#334155",
        )
    ax1.set_title("Metode Elbow (Nilai Inersia / WCSS)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Jumlah Cluster (k)")
    ax1.set_ylabel("Inertia (Within-Cluster Sum of Squares)")
    ax1.set_xticks(k_vals)
    ax1.legend(frameon=True, fontsize=8.5)

    # Plot 2: Silhouette Score
    ax2.plot(k_vals, silhouettes, marker="s", linewidth=2.4, markersize=7, color="#7C3AED")
    ax2.axvline(
        k_best_sil,
        color="#DC2626",
        linestyle="--",
        linewidth=1.6,
        label=f"Silhouette Tertinggi (k={k_best_sil})",
    )
    ax2.axvline(
        selected_k,
        color="#059669",
        linestyle=":",
        linewidth=2.0,
        label=f"k Dipilih (k={selected_k})",
    )
    for k, val in zip(k_vals, silhouettes):
        ax2.annotate(
            f"{val:.3f}",
            (k, val),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
            color="#334155",
        )
    ax2.set_title("Evaluasi Silhouette Score per Nilai k", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Jumlah Cluster (k)")
    ax2.set_ylabel("Silhouette Score (Mendekati 1 = Lebih Optimal)")
    ax2.set_xticks(k_vals)
    ax2.set_ylim(
        min(0.0, float(silhouettes.min()) - 0.08),
        min(1.05, float(silhouettes.max()) + 0.12),
    )
    ax2.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    return fig


def plot_indonesia_map(
    df_result: pd.DataFrame,
    province_col: str,
    feature_cols: list[str],
) -> go.Figure:
    """Membuat peta interaktif persebaran cluster pada 38 provinsi di Indonesia."""
    df_map = df_result.copy()
    df_map["lat"] = df_map[province_col].map(
        lambda name: PROVINCE_COORDS.get(str(name).strip(), (np.nan, np.nan))[0]
    )
    df_map["lon"] = df_map[province_col].map(
        lambda name: PROVINCE_COORDS.get(str(name).strip(), (np.nan, np.nan))[1]
    )
    df_map = df_map.dropna(subset=["lat", "lon"]).copy()
    df_map["marker_size"] = 16

    cluster_order = sorted(df_map["Cluster"].unique().tolist())
    category_order = [f"Cluster {c}" for c in cluster_order]
    color_map = {f"Cluster {c}": _cluster_color(c) for c in cluster_order}

    hover_data: dict[str, object] = {
        "lat": False,
        "lon": False,
        "marker_size": False,
        "Prioritas Program": True,
        "Karakteristik Dominan": True,
    }
    for col in feature_cols:
        hover_data[col] = ":.2f"

    fig = px.scatter_geo(
        df_map,
        lat="lat",
        lon="lon",
        color="Label Cluster",
        hover_name=province_col,
        hover_data=hover_data,
        size="marker_size",
        size_max=18,
        category_orders={"Label Cluster": category_order},
        color_discrete_map=color_map,
        title="Peta Persebaran Cluster Penyakit Menular di 38 Provinsi Indonesia (BPS 2025)",
    )

    fig.update_traces(
        marker={"line": {"width": 1.3, "color": "#FFFFFF"}, "opacity": 0.92}
    )
    fig.update_geos(
        projection_type="mercator",
        lataxis_range=[-11.8, 7.2],
        lonaxis_range=[94.2, 142.2],
        showland=True,
        landcolor="#F1F5F9",
        showocean=True,
        oceancolor="#E0F2FE",
        showcountries=True,
        countrycolor="#94A3B8",
        showcoastlines=True,
        coastlinecolor="#64748B",
        resolution=50,
    )
    fig.update_layout(
        height=500,
        margin={"l": 10, "r": 10, "t": 48, "b": 10},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": -0.1,
            "xanchor": "center",
            "x": 0.5,
            "title": "",
        },
        font={"family": "Inter, Segoe UI, sans-serif", "size": 12},
    )
    return fig


def plot_pca_clusters(
    df_result: pd.DataFrame,
    pca_proj: PCAProjection,
    province_col: str,
    label_map: dict[int, int] | None = None,
    title: str = "Visualisasi Cluster Provinsi (Proyeksi PCA 2D)",
    show_centroids: bool = True,
) -> plt.Figure:
    """Menampilkan scatter plot 2D hasil proyeksi PCA dengan label provinsi dan centroid."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    clusters = sorted(df_result["Cluster"].unique().tolist())
    coords = pca_proj.coords_2d

    for c in clusters:
        mask = (df_result["Cluster"] == c).values
        color = _cluster_color(c)
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=110,
            color=color,
            edgecolors="#FFFFFF",
            linewidth=1.2,
            alpha=0.9,
            label=f"Cluster {c} ({int(mask.sum())} provinsi)",
            zorder=3,
        )

    # Tampilkan label nama provinsi pada titik data
    for idx, prov_name in enumerate(df_result[province_col].tolist()):
        ax.annotate(
            prov_name,
            (coords[idx, 0], coords[idx, 1]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7.6,
            color="#1E293B",
            alpha=0.9,
        )

    # Tampilkan centroid K-Means jika tersedia
    if show_centroids and pca_proj.centroids_2d is not None:
        for orig_idx, (cx, cy) in enumerate(pca_proj.centroids_2d):
            mapped_c = label_map.get(orig_idx, orig_idx + 1) if label_map else orig_idx + 1
            ax.scatter(
                cx,
                cy,
                marker="*",
                s=340,
                color=_cluster_color(mapped_c),
                edgecolors="#0F172A",
                linewidth=1.3,
                zorder=5,
            )
            ax.annotate(
                f"C{mapped_c}",
                (cx, cy),
                textcoords="offset points",
                xytext=(0, -14),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
                zorder=6,
            )

    var1 = pca_proj.explained_variance_ratio[0] * 100
    var2 = pca_proj.explained_variance_ratio[1] * 100
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(f"Principal Component 1 ({var1:.1f}% varians)")
    ax.set_ylabel(f"Principal Component 2 ({var2:.1f}% varians)")
    ax.legend(loc="best", frameon=True, fontsize=8.8)
    fig.tight_layout()
    return fig


def plot_cluster_heatmap(
    profiles: list[ClusterPriorityProfile],
    feature_cols: list[str],
) -> plt.Figure:
    """Heatmap profil rata-rata penyakit tiap cluster (warna: Z-Score vs Nasional, teks: nilai asli)."""
    sns.set_theme(style="white")
    cluster_names = [f"Cluster {p.cluster_id}\n({p.province_count} prov)" for p in profiles]
    short_cols = [_short_label(col) for col in feature_cols]

    z_matrix = np.array([[p.z_scores[col] for col in feature_cols] for p in profiles])
    val_matrix = np.array([[p.mean_values[col] for col in feature_cols] for p in profiles])

    annot_labels = np.empty_like(z_matrix, dtype=object)
    for r in range(z_matrix.shape[0]):
        for c in range(z_matrix.shape[1]):
            annot_labels[r, c] = f"{val_matrix[r, c]:.2f}\n(z={z_matrix[r, c]:+.2f})"

    fig, ax = plt.subplots(figsize=(11.5, max(3.6, 1.05 * len(profiles) + 1.5)))
    sns.heatmap(
        z_matrix,
        annot=annot_labels,
        fmt="",
        cmap="RdYlBu_r",
        center=0.0,
        linewidths=0.8,
        linecolor="#FFFFFF",
        xticklabels=short_cols,
        yticklabels=cluster_names,
        cbar_kws={"label": "Z-Score Relatif Terhadap Rata-rata Nasional"},
        ax=ax,
    )
    ax.set_title(
        "Heatmap Profil Karakteristik Penyakit per Cluster (Nilai Asli & Z-Score Nasional)",
        fontsize=11.8,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(axis="x", rotation=18, labelsize=9.2)
    ax.tick_params(axis="y", rotation=0, labelsize=9.5)
    fig.tight_layout()
    return fig


def plot_cluster_radar(
    profiles: list[ClusterPriorityProfile],
    df_imputed: pd.DataFrame,
    feature_cols: list[str],
) -> go.Figure:
    """Radar chart interaktif perbandingan profil indikator penyakit antar cluster (skala 0-1)."""
    categories = [_short_label(col) for col in feature_cols]
    categories_closed = categories + [categories[0]]

    mins = df_imputed[feature_cols].min()
    maxs = df_imputed[feature_cols].max()
    ranges = (maxs - mins).replace(0, 1.0)

    fig = go.Figure()
    for p in profiles:
        norm_vals = [
            float((p.mean_values[col] - mins[col]) / ranges[col]) for col in feature_cols
        ]
        norm_closed = norm_vals + [norm_vals[0]]
        color = _cluster_color(p.cluster_id)

        fig.add_trace(
            go.Scatterpolar(
                r=norm_closed,
                theta=categories_closed,
                fill="toself",
                name=f"Cluster {p.cluster_id} ({p.province_count} prov)",
                line={"color": color, "width": 2.2},
                opacity=0.65,
            )
        )

    fig.update_layout(
        polar={"radialaxis": {"visible": True, "range": [0, 1]}},
        title="Radar Chart Profil Relatif Indikator Penyakit per Cluster (Ternormalisasi 0–1)",
        height=440,
        margin={"l": 40, "r": 40, "t": 55, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.2, "xanchor": "center", "x": 0.5},
    )
    return fig


def plot_silhouette_bars(
    df_result: pd.DataFrame,
    sample_silhouettes: np.ndarray,
    avg_silhouette: float,
    province_col: str,
) -> plt.Figure:
    """Menampilkan Silhouette Plot per cluster untuk melihat kohesi dan separasi tiap provinsi."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5.5))

    y_lower = 2
    clusters = sorted(df_result["Cluster"].unique().tolist())

    for c in clusters:
        mask = (df_result["Cluster"] == c).values
        c_sil = np.sort(sample_silhouettes[mask])
        size_c = len(c_sil)
        y_upper = y_lower + size_c
        color = _cluster_color(c)

        ax.fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            c_sil,
            facecolor=color,
            edgecolor=color,
            alpha=0.78,
            label=f"Cluster {c} (n={size_c}, rerata={c_sil.mean():.3f})",
        )
        ax.text(-0.04, y_lower + 0.5 * size_c, f"C{c}", fontweight="bold", va="center", ha="right")
        y_lower = y_upper + 2

    ax.axvline(
        avg_silhouette,
        color="#0F172A",
        linestyle="--",
        linewidth=1.8,
        label=f"Rata-rata Silhouette = {avg_silhouette:.4f}",
    )
    ax.set_title("Silhouette Plot Kualitas Pengelompokan per Cluster", fontsize=11.8, fontweight="bold")
    ax.set_xlabel("Nilai Koefisien Silhouette")
    ax.set_ylabel("Cluster & Anggota Provinsi")
    ax.set_yticks([])
    ax.set_xlim(min(-0.15, float(sample_silhouettes.min()) - 0.08), 1.0)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_dendrogram(
    linkage_matrix: np.ndarray,
    province_names: list[str],
    k: int,
) -> plt.Figure:
    """Menampilkan Dendrogram Hierarchical Clustering (Euclidean Distance + Ward Linkage)."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12.5, 5.8))

    # Hitung tinggi ambang potong (cut threshold) agar warna cabang sesuai jumlah cluster k
    n_merges = len(linkage_matrix)
    if 1 < k <= n_merges:
        upper_dist = linkage_matrix[n_merges - k + 1, 2]
        lower_dist = linkage_matrix[n_merges - k, 2]
        cut_height = (upper_dist + lower_dist) / 2.0
    else:
        cut_height = 0.0

    dendrogram(
        linkage_matrix,
        labels=province_names,
        leaf_rotation=90,
        leaf_font_size=8.5,
        color_threshold=cut_height if cut_height > 0 else None,
        above_threshold_color="#64748B",
        ax=ax,
    )

    if cut_height > 0:
        ax.axhline(
            y=cut_height,
            color="#DC2626",
            linestyle="--",
            linewidth=1.6,
            label=f"Batas Potong untuk k = {k} (jarak = {cut_height:.2f})",
        )
        ax.legend(loc="upper right", frameon=True, fontsize=9)

    ax.set_title(
        "Dendrogram Hierarchical Clustering (Agglomerative — Euclidean Distance & Ward Linkage)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Provinsi di Indonesia (38 Provinsi)")
    ax.set_ylabel("Jarak Ward (Euclidean)")
    fig.tight_layout()
    return fig


def plot_method_comparison_bar(df_comparison: pd.DataFrame) -> plt.Figure:
    """Grafik batang perbandingan Silhouette Score dan Processing Time: K-Means vs Hierarchical."""
    sns.set_theme(style="whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    methods = ["K-Means\n(Usulan)", "Hierarchical Ward\n(Pembanding)"]
    colors = ["#2563EB", "#7C3AED"]

    sil_vals = df_comparison["Silhouette Score"].values
    time_vals = df_comparison["Rata-rata 10x Run (ms)"].values

    bars1 = ax1.bar(methods, sil_vals, color=colors, width=0.48, edgecolor="#1E293B", linewidth=0.8)
    ax1.set_title("Perbandingan Silhouette Score\n(Semakin Tinggi Semakin Baik)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Silhouette Score")
    ax1.set_ylim(0, min(1.05, float(max(sil_vals)) + 0.15))
    for bar, val in zip(bars1, sil_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    bars2 = ax2.bar(methods, time_vals, color=colors, width=0.48, edgecolor="#1E293B", linewidth=0.8)
    ax2.set_title("Perbandingan Processing Time\n(Semakin Rendah Semakin Cepat)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Waktu Proses Rata-rata (ms)")
    ax2.set_ylim(0, float(max(time_vals)) * 1.28 + 0.5)
    for bar, val in zip(bars2, time_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + float(max(time_vals)) * 0.03,
            f"{val:.3f} ms",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    fig.tight_layout()
    return fig
