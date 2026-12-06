"""Aplikasi Web Data Mining: Clustering Penyakit Menular Provinsi Indonesia (BPS 2025).

Implementasi Algoritma K-Means untuk Pengelompokan Jenis Penyakit Berdasarkan
Provinsi Untuk Prioritas Program Kesehatan — Kelompok 5, Teknik Informatika,
Universitas Katolik De La Salle Manado (2026).
"""

from __future__ import annotations

import html
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.clustering import (
    compare_methods,
    compute_pca_projection,
    evaluate_k_range,
    run_hierarchical,
    run_kmeans,
)
from src.preprocessing import (
    SHORT_LABELS,
    load_dataset,
    preprocess_data,
    summarize_dataset,
)
from src.priority import INVERSE_RISK_FEATURES, analyze_cluster_priorities
from src.visualization import (
    plot_cluster_heatmap,
    plot_cluster_radar,
    plot_dendrogram,
    plot_elbow_and_silhouette,
    plot_indonesia_map,
    plot_method_comparison_bar,
    plot_outlier_boxplots,
    plot_pca_clusters,
    plot_silhouette_bars,
)

DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "kasus_penyakit_bps_2025.csv"

st.set_page_config(
    page_title="Clustering Penyakit Provinsi Indonesia | K-Means",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS untuk tampilan dashboard kesehatan yang bersih dan profesional
st.markdown(
    """
    <style>
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1D4ED8 55%, #0284C7 100%);
            padding: 1.6rem 2rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1.4rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.3);
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            margin-bottom: 0.6rem;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 800;
            line-height: 1.25;
            margin: 0 0 0.45rem 0;
        }
        .hero-subtitle {
            font-size: 0.94rem;
            opacity: 0.92;
            margin: 0;
            line-height: 1.5;
        }
        .priority-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .priority-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.6rem;
        }
        .priority-badge {
            display: inline-block;
            color: #FFFFFF;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
        }
        .province-chip {
            display: inline-block;
            background: #F1F5F9;
            color: #1E293B;
            border: 1px solid #CBD5E1;
            border-radius: 6px;
            padding: 0.16rem 0.52rem;
            margin: 0.16rem 0.2rem 0.16rem 0;
            font-size: 0.82rem;
            font-weight: 500;
        }
        .section-note {
            background: #F8FAFC;
            border-left: 4px solid #2563EB;
            padding: 0.8rem 1rem;
            border-radius: 0 8px 8px 0;
            margin-bottom: 1rem;
            font-size: 0.9rem;
            color: #334155;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_default_bps_data() -> pd.DataFrame:
    """Memuat dataset resmi BPS 2025 bawaan dari folder data/."""
    return load_dataset(DEFAULT_DATA_PATH)


def style_imputed_table(
    df_imputed: pd.DataFrame,
    missing_mask: pd.DataFrame,
    feature_cols: list[str],
):
    """Menyorot sel yang diimputasi dengan warna kuning lembut pada tabel Streamlit."""

    def highlight_cells(df: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=df.index, columns=df.columns)
        for col in feature_cols:
            if col in styles.columns and col in missing_mask.columns:
                mask = missing_mask[col].values
                styles.loc[mask, col] = (
                    "background-color: #FEF3C7; color: #92400E; font-weight: 700;"
                )
        return styles

    fmt_map = {col: "{:.2f}" for col in feature_cols if col in df_imputed.columns}
    return df_imputed.style.apply(highlight_cells, axis=None).format(fmt_map)


def render_hero_header() -> None:
    """Menampilkan header utama aplikasi."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">DATA MINING • KELOMPOK 5 • UNIKA DE LA SALLE MANADO (2026)</div>
            <div class="hero-title">
                Implementasi Algoritma K-Means untuk Pengelompokan Jenis Penyakit Berdasarkan Provinsi
            </div>
            <p class="hero-subtitle">
                Sistem analisis clustering data sekunder <strong>Badan Pusat Statistik (BPS) 2025</strong>
                untuk mendukung perumusan prioritas program kesehatan (TBC, HIV/AIDS, Kusta, Malaria, dan DBD)
                pada 38 provinsi di Indonesia, lengkap dengan evaluasi <em>Silhouette Score</em>,
                <em>Processing Time</em>, serta pembanding <em>Hierarchical Clustering (Ward Linkage)</em>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    render_hero_header()

    # =========================================================================
    # SIDEBAR: KONFIGURASI DATASET & PARAMETER EKSPERIMEN
    # =========================================================================
    with st.sidebar:
        st.header("⚙️ Konfigurasi Sistem")

        data_source = st.radio(
            "Sumber Dataset",
            options=["Dataset Resmi BPS 2025 (Bawaan)", "Unggah File CSV / Excel"],
            index=0,
        )

        df_raw: pd.DataFrame | None = None
        if data_source == "Unggah File CSV / Excel":
            uploaded_file = st.file_uploader(
                "Unggah dataset penyakit (.csv / .xlsx)",
                type=["csv", "xlsx", "xls"],
                help="Format kolom: Provinsi diikuti kolom indikator penyakit menular BPS.",
            )
            if uploaded_file is not None:
                try:
                    df_raw = load_dataset(uploaded_file, filename=uploaded_file.name)
                    st.success(f"Berhasil memuat `{uploaded_file.name}` ({len(df_raw)} baris).")
                except Exception as exc:
                    st.error(f"Gagal membaca file: {exc}")
                    st.stop()
            else:
                st.info("Belum ada file diunggah. Menggunakan dataset bawaan BPS 2025 sementara.")
                df_raw = load_default_bps_data()
        else:
            df_raw = load_default_bps_data()

        if DEFAULT_DATA_PATH.exists():
            st.download_button(
                label="📥 Unduh Dataset BPS 2025 (.csv)",
                data=DEFAULT_DATA_PATH.read_bytes(),
                file_name="kasus_penyakit_bps_2025.csv",
                mime="text/csv",
                width="stretch",
            )

        st.divider()
        st.subheader("1. Pra-pemrosesan Data")
        imputation_choice = st.selectbox(
            "Metode Imputasi Missing Value ('—')",
            options=["Median (Direkomendasikan)", "Mean (Rata-rata)"],
            index=0,
            help="Median lebih tahan terhadap outlier ekstrem pada Malaria, Kusta, dan DBD.",
        )
        imputation_method = "median" if imputation_choice.startswith("Median") else "mean"

        scaler_choice = st.selectbox(
            "Metode Normalisasi Fitur",
            options=["StandardScaler (Z-Score)", "MinMaxScaler (0 - 1)"],
            index=0,
            help="Menyetarakan skala atribut agar jarak Euclidean K-Means tidak bias terhadap angka besar.",
        )
        scaler_method = "standard" if scaler_choice.startswith("Standard") else "minmax"

        st.divider()
        st.subheader("2. Parameter Clustering")
        max_k_allowed = max(3, min(10, len(df_raw) - 1))
        selected_k = st.slider(
            "Jumlah Cluster (k)",
            min_value=2,
            max_value=min(8, max_k_allowed),
            value=min(4, max_k_allowed),
            help="Jumlah kelompok provinsi yang akan dibentuk oleh K-Means & Hierarchical Clustering.",
        )
        random_state = st.number_input(
            "Random State (Seed)",
            min_value=0,
            max_value=9999,
            value=42,
            step=1,
            help="Menjaga konsistensi hasil inisialisasi centroid K-Means agar reproducible.",
        )

        st.divider()
        st.markdown(
            """
            **Tim Penyusun (Kelompok 5):**
            - Edrick Reynald Kowijaya (`24013069`)
            - Miracle Evan Ponto (`24013045`)
            - Jason Mononimbar (`24013044`)

            *Teknik Informatika — Fakultas Teknik*
            *Universitas Katolik De La Salle Manado*
            """
        )

    # =========================================================================
    # PIPELINE DATA MINING UTAMA
    # =========================================================================
    prep = preprocess_data(
        df_raw=df_raw,
        imputation_method=imputation_method,
        scaler_method=scaler_method,
    )

    if len(prep.df_imputed) < 3 or len(prep.feature_cols) < 2:
        st.error("Dataset minimal harus memiliki 3 baris provinsi dan 2 kolom indikator numerik.")
        st.stop()

    df_summary = summarize_dataset(
        prep.df_raw, prep.df_parsed, prep.province_col, prep.feature_cols
    )
    df_eval_k, k_elbow, k_best_sil = evaluate_k_range(
        prep.X_scaled,
        k_min=2,
        k_max=min(10, len(prep.df_imputed) - 1),
        random_state=int(random_state),
    )

    kmeans_res = run_kmeans(
        prep.X_scaled,
        k=selected_k,
        random_state=int(random_state),
    )
    hier_res = run_hierarchical(prep.X_scaled, k=selected_k)
    df_comp, comp_summary = compare_methods(kmeans_res, hier_res)

    df_kmeans_result, df_cluster_means, kmeans_profiles, kmeans_label_map = (
        analyze_cluster_priorities(
            prep.df_imputed,
            kmeans_res.labels,
            prep.feature_cols,
            prep.province_col,
        )
    )
    df_hier_result, _, _, _ = analyze_cluster_priorities(
        prep.df_imputed,
        hier_res.labels,
        prep.feature_cols,
        prep.province_col,
    )

    pca_kmeans = compute_pca_projection(prep.X_scaled, kmeans_res.centroids_scaled)
    pca_hier = compute_pca_projection(prep.X_scaled, None)

    # =========================================================================
    # NAVIGASI TAB SESUAI BAB III METODOLOGI PROPOSAL
    # =========================================================================
    tab_eda, tab_prep, tab_elbow, tab_kmeans, tab_compare, tab_priority = st.tabs(
        [
            "📊 1. Dataset & EDA",
            "🧹 2. Pra-pemrosesan",
            "📈 3. Elbow & Nilai k",
            "🗺️ 4. Hasil K-Means",
            "⚖️ 5. Pembanding Hierarchical",
            "🏥 6. Prioritas Kesehatan",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: DATASET & EDA
    # -------------------------------------------------------------------------
    with tab_eda:
        total_missing = int(prep.missing_mask.sum().sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Jumlah Provinsi", f"{len(prep.df_raw)}")
        c2.metric("Atribut Penyakit", f"{len(prep.feature_cols)}")
        c3.metric("Total Missing Value ('—')", f"{total_missing}")
        c4.metric("Tahun Publikasi BPS", "2025")

        st.markdown(
            """
            <div class="section-note">
                <strong>Sumber Data:</strong> Publikasi resmi Badan Pusat Statistik (BPS) Tahun 2025,
                <em>"Kasus Penyakit Menurut Provinsi dan Jenis Penyakit"</em> (38 provinsi di Indonesia).
                Seluruh data diproses utuh tanpa split train/test karena clustering bersifat
                <em>unsupervised learning</em>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Ringkasan Kualitas Data (Sesuai Tabel 3.1 Proposal)")
        st.dataframe(df_summary, width="stretch", hide_index=True)

        st.subheader("Data Mentah Kasus Penyakit per Provinsi (Sesuai Tabel 3.2 Proposal)")
        st.dataframe(prep.df_raw, width="stretch", hide_index=True)

        st.subheader("Statistik Deskriptif (Sebelum Imputasi)")
        desc = prep.df_parsed[prep.feature_cols].describe().T
        desc = desc[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(2)
        st.dataframe(desc, width="stretch")

        st.subheader("Visualisasi Distribusi & Deteksi Outlier (IQR)")
        fig_box = plot_outlier_boxplots(prep.df_parsed, prep.feature_cols)
        st.pyplot(fig_box, clear_figure=True)
        plt.close(fig_box)

    # -------------------------------------------------------------------------
    # TAB 2: PRA-PEMROSESAN DATA
    # -------------------------------------------------------------------------
    with tab_prep:
        st.markdown(
            f"""
            <div class="section-note">
                <strong>Konfigurasi Aktif (Section 3.5 Experimental Setup):</strong>
                Imputasi <em>Missing Value</em> menggunakan <strong>{prep.imputation_method}</strong>
                dan normalisasi fitur menggunakan <strong>{prep.scaler_method}</strong> agar
                perhitungan jarak Euclidean pada K-Means tidak didominasi atribut berskala ribuan
                seperti <em>HIV/AIDS Kasus Baru</em>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader(f"Nilai Imputasi ({prep.imputation_method}) yang Diterapkan")
        imp_cols = st.columns(3)
        missing_per_col = prep.missing_mask.sum()
        shown_idx = 0
        for col in prep.feature_cols:
            m_count = int(missing_per_col[col])
            if m_count > 0:
                with imp_cols[shown_idx % 3]:
                    st.metric(
                        label=f"{SHORT_LABELS.get(col, col)} ({m_count} kosong)",
                        value=f"{prep.imputation_values[col]:.2f}",
                    )
                shown_idx += 1
        if shown_idx == 0:
            st.success("Tidak terdapat missing value pada dataset ini.")

        st.subheader("1. Data Setelah Imputasi Missing Value")
        st.caption(
            "Sel berwarna kuning menandakan data yang sebelumnya bernilai kosong ('—') dan telah diisi menggunakan metode imputasi terpilih."
        )
        st.dataframe(
            style_imputed_table(prep.df_imputed, prep.missing_mask, prep.feature_cols),
            width="stretch",
            hide_index=True,
        )

        st.subheader(f"2. Data Setelah Normalisasi ({prep.scaler_method})")
        fmt_scaled = {col: "{:.4f}" for col in prep.feature_cols}
        st.dataframe(
            prep.df_scaled.style.format(fmt_scaled),
            width="stretch",
            hide_index=True,
        )

    # -------------------------------------------------------------------------
    # TAB 3: PENENTUAN NILAI K OPTIMAL (ELBOW & SILHOUETTE)
    # -------------------------------------------------------------------------
    with tab_elbow:
        m1, m2, m3 = st.columns(3)
        m1.metric("Rekomendasi Metode Elbow", f"k = {k_elbow}")
        m2.metric("Silhouette Score Tertinggi", f"k = {k_best_sil}")
        m3.metric("Nilai k Dipilih Saat Ini", f"k = {selected_k}")

        st.markdown(
            """
            <div class="section-note">
                <strong>Panduan Membaca Grafik:</strong> Metode <em>Elbow</em> mencari titik "siku" di mana
                penurunan nilai Inersia (WCSS) mulai melandai secara signifikan, sedangkan
                <em>Silhouette Score</em> mengukur kualitas pemisahan antar cluster (mendekati 1 semakin baik).
                Ubah slider <strong>Jumlah Cluster (k)</strong> di sidebar untuk menguji pengaruh nilai k.
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig_elbow = plot_elbow_and_silhouette(df_eval_k, k_elbow, k_best_sil, selected_k)
        st.pyplot(fig_elbow, clear_figure=True)
        plt.close(fig_elbow)

        st.subheader("Tabel Evaluasi Rentang Nilai k")
        st.dataframe(
            df_eval_k.style.format(
                {
                    "Inertia (WCSS)": "{:.2f}",
                    "Silhouette Score": "{:.4f}",
                    "Processing Time (ms)": "{:.3f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    # -------------------------------------------------------------------------
    # TAB 4: HASIL CLUSTERING K-MEANS & VISUALISASI
    # -------------------------------------------------------------------------
    with tab_kmeans:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Jumlah Cluster (k)", f"{kmeans_res.k} Cluster")
        k2.metric("Silhouette Score", f"{kmeans_res.silhouette:.4f}")
        k3.metric("Inertia (WCSS)", f"{kmeans_res.inertia:.2f}")
        k4.metric("Processing Time", f"{kmeans_res.processing_time_ms:.3f} ms")

        st.subheader("Peta Persebaran Cluster 38 Provinsi Indonesia")
        fig_map = plot_indonesia_map(df_kmeans_result, prep.province_col, prep.feature_cols)
        st.plotly_chart(fig_map, width="stretch")

        col_left, col_right = st.columns([1.15, 0.85])
        with col_left:
            st.subheader("Visualisasi Cluster & Centroid (PCA 2D)")
            fig_pca = plot_pca_clusters(
                df_kmeans_result,
                pca_kmeans,
                prep.province_col,
                label_map=kmeans_label_map,
                title=f"Hasil Clustering K-Means (k = {selected_k}) — Proyeksi PCA 2D",
                show_centroids=True,
            )
            st.pyplot(fig_pca, clear_figure=True)
            plt.close(fig_pca)

        with col_right:
            st.subheader("Profil Relatif Cluster (Radar Chart)")
            fig_radar = plot_cluster_radar(kmeans_profiles, prep.df_imputed, prep.feature_cols)
            st.plotly_chart(fig_radar, width="stretch")

        st.subheader("Heatmap Karakteristik Penyakit per Cluster")
        fig_heat = plot_cluster_heatmap(kmeans_profiles, prep.feature_cols)
        st.pyplot(fig_heat, clear_figure=True)
        plt.close(fig_heat)

        with st.expander("Lihat Silhouette Plot per Provinsi"):
            fig_sil = plot_silhouette_bars(
                df_kmeans_result,
                kmeans_res.sample_silhouettes,
                kmeans_res.silhouette,
                prep.province_col,
            )
            st.pyplot(fig_sil, clear_figure=True)
            plt.close(fig_sil)

        st.subheader("Rata-rata Nilai Indikator Penyakit per Cluster vs Nasional")
        st.dataframe(df_cluster_means, width="stretch", hide_index=True)

        st.subheader("Tabel Lengkap Hasil Pengelompokan Provinsi (K-Means)")
        display_cols = [
            prep.province_col,
            "Label Cluster",
            "Prioritas Program",
            "Karakteristik Dominan",
            *prep.feature_cols,
        ]
        st.dataframe(
            df_kmeans_result.sort_values(["Cluster", prep.province_col])[display_cols],
            width="stretch",
            hide_index=True,
        )

        csv_export = df_kmeans_result[display_cols].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="📥 Unduh Hasil Clustering K-Means (.csv)",
            data=csv_export,
            file_name=f"hasil_clustering_kmeans_k{selected_k}.csv",
            mime="text/csv",
        )

    # -------------------------------------------------------------------------
    # TAB 5: PEMBANDING HIERARCHICAL CLUSTERING (WARD LINKAGE)
    # -------------------------------------------------------------------------
    with tab_compare:
        st.markdown(
            """
            <div class="section-note">
                <strong>Evaluasi Perbandingan (Section 3.3 & 3.4 Proposal):</strong>
                Algoritma <strong>K-Means</strong> dibandingkan dengan metode pembanding
                <strong>Hierarchical Clustering (Agglomerative)</strong> menggunakan metrik
                <em>Euclidean Distance</em> dan kriteria <em>Ward Linkage</em> berdasarkan dua metrik
                utama: <strong>Silhouette Score</strong> dan <strong>Processing Time</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        cm1, cm2, cm3 = st.columns(3)
        cm1.metric(
            "Unggul di Silhouette Score",
            str(comp_summary["silhouette_winner"]),
            delta=f"Selisih {comp_summary['silhouette_diff']:+.4f} (K-Means vs Ward)",
        )
        cm2.metric("Lebih Cepat (Processing Time)", str(comp_summary["speed_winner"]))
        cm3.metric(
            "Kesepakatan Cluster (Adjusted Rand Index)",
            f"{comp_summary['adjusted_rand_index']:.4f}",
            help="ARI mendekati 1 menandakan kedua metode menghasilkan pengelompokan provinsi yang sangat mirip.",
        )

        st.subheader("Tabel Perbandingan Performa Metode")
        st.dataframe(df_comp, width="stretch", hide_index=True)

        fig_bar_comp = plot_method_comparison_bar(df_comp)
        st.pyplot(fig_bar_comp, clear_figure=True)
        plt.close(fig_bar_comp)

        st.subheader("Dendrogram Hierarchical Clustering (Euclidean Distance & Ward Linkage)")
        fig_dendro = plot_dendrogram(
            hier_res.linkage_matrix,
            prep.df_imputed[prep.province_col].tolist(),
            k=selected_k,
        )
        st.pyplot(fig_dendro, clear_figure=True)
        plt.close(fig_dendro)

        st.subheader("Perbandingan Visualisasi PCA 2D: K-Means vs Hierarchical")
        v1, v2 = st.columns(2)
        with v1:
            fig_pca_km = plot_pca_clusters(
                df_kmeans_result,
                pca_kmeans,
                prep.province_col,
                label_map=kmeans_label_map,
                title=f"K-Means (k={selected_k}, Silhouette={kmeans_res.silhouette:.4f})",
                show_centroids=True,
            )
            st.pyplot(fig_pca_km, clear_figure=True)
            plt.close(fig_pca_km)
        with v2:
            fig_pca_hc = plot_pca_clusters(
                df_hier_result,
                pca_hier,
                prep.province_col,
                label_map=None,
                title=f"Hierarchical Ward (k={selected_k}, Silhouette={hier_res.silhouette:.4f})",
                show_centroids=False,
            )
            st.pyplot(fig_pca_hc, clear_figure=True)
            plt.close(fig_pca_hc)

        st.subheader("Perbandingan Penempatan Cluster per Provinsi")
        df_side_by_side = pd.DataFrame(
            {
                prep.province_col: df_kmeans_result[prep.province_col],
                "Cluster K-Means": df_kmeans_result["Label Cluster"],
                "Cluster Hierarchical (Ward)": df_hier_result["Label Cluster"],
                "Prioritas K-Means": df_kmeans_result["Prioritas Program"],
            }
        )
        st.dataframe(df_side_by_side, width="stretch", hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 6: REKOMENDASI PRIORITAS PROGRAM KESEHATAN
    # -------------------------------------------------------------------------
    with tab_priority:
        st.markdown(
            """
            <div class="section-note">
                <strong>Dukungan Pengambilan Keputusan:</strong> Setiap cluster diurutkan otomatis
                berdasarkan indeks beban dan kerentanan penyakit terhadap rata-rata nasional
                (memperhitungkan arah indikator: <em>Keberhasilan Pengobatan TBC rendah</em>
                meningkatkan risiko). Hasil ini membantu Kementerian Kesehatan & Dinas Kesehatan
                mengalokasikan anggaran, obat, tenaga medis, dan program penyuluhan secara tepat sasaran.
            </div>
            """,
            unsafe_allow_html=True,
        )

        for profile in kmeans_profiles:
            chips_html = "".join(
                f'<span class="province-chip">{html.escape(str(prov))}</span>'
                for prov in sorted(profile.provinces)
            )
            issues_html = "".join(
                f"<li><strong>{html.escape(issue)}</strong></li>"
                for issue in profile.dominant_issues
            )
            recs_html = "".join(
                f"<li>{html.escape(rec)}</li>" for rec in profile.recommendations
            )

            st.markdown(
                f"""
                <div class="priority-card" style="border-left: 6px solid {profile.badge_color};">
                    <div class="priority-header">
                        <div>
                            <strong style="font-size: 1.12rem; color: #0F172A;">
                                Cluster {profile.cluster_id}: {html.escape(profile.profile_title)}
                            </strong>
                            <span style="color: #64748B; font-size: 0.9rem; margin-left: 0.5rem;">
                                ({profile.province_count} Provinsi • Skor Kerentanan: {profile.risk_score:+.2f})
                            </span>
                        </div>
                        <span class="priority-badge" style="background-color: {profile.badge_color};">
                            {html.escape(profile.priority_level)}
                        </span>
                    </div>
                    <div style="margin: 0.55rem 0 0.75rem 0;">
                        <div style="font-size: 0.84rem; font-weight: 700; color: #475569; margin-bottom: 0.3rem;">
                            Anggota Wilayah Provinsi:
                        </div>
                        {chips_html}
                    </div>
                    <div style="display: grid; grid-template-columns: 1fr 1.5fr; gap: 1rem; margin-top: 0.6rem;">
                        <div>
                            <div style="font-size: 0.86rem; font-weight: 700; color: #0F172A; margin-bottom: 0.25rem;">
                                Karakteristik Isu Dominan:
                            </div>
                            <ul style="margin: 0; padding-left: 1.15rem; font-size: 0.88rem; color: #334155;">
                                {issues_html}
                            </ul>
                        </div>
                        <div>
                            <div style="font-size: 0.86rem; font-weight: 700; color: #0F172A; margin-bottom: 0.25rem;">
                                Rekomendasi Program Prioritas Kesehatan:
                            </div>
                            <ul style="margin: 0; padding-left: 1.15rem; font-size: 0.88rem; color: #334155;">
                                {recs_html}
                            </ul>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.subheader("🔍 Inspeksi Detail & Rekomendasi per Provinsi")
        selected_prov = st.selectbox(
            "Pilih Provinsi untuk Melihat Profil Lengkap vs Rata-rata Nasional",
            options=sorted(df_kmeans_result[prep.province_col].tolist()),
        )

        prov_row = df_kmeans_result[df_kmeans_result[prep.province_col] == selected_prov].iloc[0]
        prov_cluster_id = int(prov_row["Cluster"])
        prov_profile = next(p for p in kmeans_profiles if p.cluster_id == prov_cluster_id)
        national_means = prep.df_imputed[prep.feature_cols].mean()

        p1, p2, p3 = st.columns(3)
        p1.metric("Provinsi Terpilih", selected_prov)
        p2.metric("Masuk Kelompok", f"Cluster {prov_cluster_id}")
        p3.metric("Tingkat Prioritas", prov_profile.priority_level)

        compare_rows = []
        for col in prep.feature_cols:
            val = float(prov_row[col])
            nat = float(national_means[col])
            diff = val - nat
            if col in INVERSE_RISK_FEATURES:
                status = "⚠️ Di Bawah Nasional (Perlu Perhatian)" if val < nat else "✅ Di Atas/Setara Nasional"
            else:
                status = "⚠️ Di Atas Rata-rata Nasional" if val > nat else "✅ Di Bawah/Setara Nasional"
            compare_rows.append(
                {
                    "Indikator Penyakit": col,
                    f"Nilai {selected_prov}": round(val, 2),
                    "Rata-rata Nasional": round(nat, 2),
                    "Selisih": f"{diff:+.2f}",
                    "Status Relatif": status,
                }
            )
        st.dataframe(pd.DataFrame(compare_rows), width="stretch", hide_index=True)

        st.info(
            f"**Rekomendasi Fokus Program untuk {selected_prov} (Cluster {prov_cluster_id} — {prov_profile.profile_title}):**\n\n"
            + "\n".join(f"- {rec}" for rec in prov_profile.recommendations)
        )


if __name__ == "__main__":
    main()
