"""Modul interpretasi cluster & rekomendasi prioritas program kesehatan.

Menganalisis profil rata-rata penyakit pada setiap cluster terhadap rata-rata
nasional, menentukan peringkat prioritas wilayah, serta menghasilkan rekomendasi
program kesehatan yang spesifik bagi Kementerian Kesehatan dan Dinas Kesehatan.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Atribut yang nilainya RENDAH menandakan RISIKO TINGGI (arah terbalik)
INVERSE_RISK_FEATURES = {
    "Angka Keberhasilan Pengobatan TBC (%)",
}

# Rekomendasi intervensi spesifik untuk setiap jenis indikator penyakit
DISEASE_INTERVENTIONS: dict[str, dict[str, str]] = {
    "Angka Penemuan TBC (%)": {
        "short": "Penemuan TBC Tinggi",
        "program": "Perluasan skrining aktif TBC (Active Case Finding), penguatan laboratorium Tes Cepat Molekuler (TCM), dan pelacakan kontak serumah.",
    },
    "Angka Keberhasilan Pengobatan TBC (%)": {
        "short": "Keberhasilan Pengobatan TBC Rendah",
        "program": "Penguatan pendampingan Pengawas Menelan Obat (PMO), pencegahan putus obat (loss to follow-up), serta monitoring pasien TBC Resisten Obat (TBC-RO).",
    },
    "HIV/AIDS Kasus Baru": {
        "short": "Kasus Baru HIV/AIDS Tinggi",
        "program": "Perluasan layanan tes HIV sukarela (VCT), peningkatan akses dan ketersediaan obat Antiretroviral (ARV), serta edukasi pencegahan pada populasi berisiko.",
    },
    "Penemuan Kasus Baru Kusta (per 100.000 Penduduk)": {
        "short": "Endemis Kusta Tinggi",
        "program": "Skrining deteksi dini bercak kulit di Puskesmas/sekolah, distribusi paket obat Multi-Drug Therapy (MDT), profilaksis kontak erat, dan kampanye penghapusan stigma.",
    },
    "Angka Kesakitan Malaria (per 1.000 Penduduk)": {
        "short": "Endemis Malaria Tinggi",
        "program": "Distribusi masif kelambu berinsektisida (LLIN), penyemprotan dinding rumah (IRS), penyediaan Rapid Diagnostic Test (RDT) & obat ACT, serta pengendalian vektor nyamuk Anopheles.",
    },
    "Angka Kesakitan DBD (per 100.000 Penduduk)": {
        "short": "Kerentanan DBD Tinggi",
        "program": "Gerakan 3M Plus dan Pemberantasan Sarang Nyamuk (PSN) berbasis jumantik, kesiapsiagaan fogging fokus & larvasidasi, serta penambahan kapasitas rawat inap saat puncak musim hujan.",
    },
}


@dataclass
class ClusterPriorityProfile:
    """Profil ringkas dan rekomendasi kebijakan untuk satu cluster."""

    cluster_id: int  # 1-based setelah diurutkan berdasarkan skor risiko
    original_label: int
    priority_rank: int
    priority_level: str
    badge_color: str
    profile_title: str
    province_count: int
    provinces: list[str]
    risk_score: float
    dominant_issues: list[str]
    recommendations: list[str]
    mean_values: dict[str, float]
    z_scores: dict[str, float]


def _assign_priority_level(rank: int, total_clusters: int) -> tuple[str, str]:
    """Menentukan kategori tingkat prioritas dan kode warna badge."""
    ratio = rank / max(1, total_clusters)
    if rank == 1:
        return "Prioritas Utama (Sangat Tinggi)", "#DC2626"
    if ratio <= 0.5:
        return "Prioritas Tinggi", "#EA580C"
    if ratio < 1.0:
        return "Prioritas Menengah", "#D97706"
    return "Prioritas Pemeliharaan (Terkendali)", "#059669"


def analyze_cluster_priorities(
    df_imputed: pd.DataFrame,
    labels: np.ndarray,
    feature_cols: list[str],
    province_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[ClusterPriorityProfile], dict[int, int]]:
    """Menganalisis karakteristik tiap cluster dan mengurutkannya berdasarkan beban penyakit.

    Returns:
        df_result: Dataframe provinsi lengkap dengan Cluster (1..K), Peringkat & Kategori Prioritas.
        df_cluster_means: Rata-rata setiap fitur penyakit per cluster (1..K) + Nasional.
        profiles: Daftar objek ClusterPriorityProfile terurut dari prioritas tertinggi.
        label_map: Pemetaan dari label asli scikit-learn (0..K-1) ke Cluster ID terurut (1..K).
    """
    df_work = df_imputed.copy()
    df_work["_raw_cluster"] = labels

    national_mean = df_imputed[feature_cols].mean()
    national_std = df_imputed[feature_cols].std(ddof=0).replace(0, 1.0)

    raw_clusters = sorted(df_work["_raw_cluster"].unique().tolist())
    temp_entries = []

    for raw_c in raw_clusters:
        subset = df_work[df_work["_raw_cluster"] == raw_c]
        c_mean = subset[feature_cols].mean()

        z_scores: dict[str, float] = {}
        risk_components: list[float] = []

        for col in feature_cols:
            z = float((c_mean[col] - national_mean[col]) / national_std[col])
            z_scores[col] = z
            # Untuk keberhasilan pengobatan TBC, nilai lebih rendah dari nasional berarti risiko lebih tinggi
            risk_contribution = -z if col in INVERSE_RISK_FEATURES else z
            risk_components.append(risk_contribution)

        # Gabungan rata-rata risiko dan lonjakan maksimal (agar wilayah dengan 1 penyakit ekstrem tetap terdeteksi)
        risk_score = float(0.6 * np.mean(risk_components) + 0.4 * np.max(risk_components))

        temp_entries.append(
            {
                "raw_label": int(raw_c),
                "provinces": subset[province_col].tolist(),
                "mean_values": {col: float(c_mean[col]) for col in feature_cols},
                "z_scores": z_scores,
                "risk_score": risk_score,
            }
        )

    # Urutkan dari skor beban/kerentanan tertinggi ke terendah
    temp_entries.sort(key=lambda item: item["risk_score"], reverse=True)

    total_clusters = len(temp_entries)
    label_map: dict[int, int] = {}
    profiles: list[ClusterPriorityProfile] = []

    for rank, entry in enumerate(temp_entries, start=1):
        raw_label = entry["raw_label"]
        label_map[raw_label] = rank
        priority_level, badge_color = _assign_priority_level(rank, total_clusters)

        # Identifikasi isu penyakit dominan pada cluster ini
        scored_issues: list[tuple[float, str]] = []
        for col in feature_cols:
            z = entry["z_scores"][col]
            severity = -z if col in INVERSE_RISK_FEATURES else z
            if severity >= 0.45:
                scored_issues.append((severity, col))

        scored_issues.sort(key=lambda pair: pair[0], reverse=True)

        dominant_issues: list[str] = []
        recommendations: list[str] = []

        if scored_issues:
            for _, col in scored_issues[:3]:
                info = DISEASE_INTERVENTIONS.get(col)
                if info:
                    dominant_issues.append(info["short"])
                    recommendations.append(info["program"])
                else:
                    dominant_issues.append(f"{col} di atas rata-rata nasional")
                    recommendations.append(
                        f"Peningkatan surveilans dan penanganan khusus pada indikator {col}."
                    )
            profile_title = " & ".join(dominant_issues[:2])
        else:
            dominant_issues.append("Seluruh indikator relatif di bawah / mendekati rata-rata nasional")
            recommendations.extend(
                [
                    "Pertahankan program surveilans rutin, imunisasi, dan deteksi dini penyakit menular di fasilitas kesehatan tingkat pertama (Puskesmas).",
                    "Alokasikan anggaran secara proporsional untuk edukasi Perilaku Hidup Bersih dan Sehat (PHBS) serta kesiapsiagaan musiman.",
                ]
            )
            profile_title = "Beban Penyakit Relatif Terkendali"

        profiles.append(
            ClusterPriorityProfile(
                cluster_id=rank,
                original_label=raw_label,
                priority_rank=rank,
                priority_level=priority_level,
                badge_color=badge_color,
                profile_title=profile_title,
                province_count=len(entry["provinces"]),
                provinces=entry["provinces"],
                risk_score=entry["risk_score"],
                dominant_issues=dominant_issues,
                recommendations=recommendations,
                mean_values=entry["mean_values"],
                z_scores=entry["z_scores"],
            )
        )

    # Susun dataframe hasil pengelompokan 38 provinsi
    profile_by_id = {p.cluster_id: p for p in profiles}
    df_result = df_imputed.copy()
    df_result["Cluster"] = [label_map[int(lbl)] for lbl in labels]
    df_result["Label Cluster"] = df_result["Cluster"].apply(lambda c: f"Cluster {c}")
    df_result["Prioritas Program"] = df_result["Cluster"].apply(
        lambda c: profile_by_id[c].priority_level
    )
    df_result["Karakteristik Dominan"] = df_result["Cluster"].apply(
        lambda c: profile_by_id[c].profile_title
    )

    # Tabel rata-rata fitur per cluster + baris pembanding rata-rata nasional
    mean_rows = []
    for p in profiles:
        row = {
            "Cluster": f"Cluster {p.cluster_id}",
            "Jumlah Provinsi": p.province_count,
            "Kategori Prioritas": p.priority_level,
        }
        for col in feature_cols:
            row[col] = round(p.mean_values[col], 2)
        mean_rows.append(row)

    national_row = {
        "Cluster": "Rata-rata Nasional",
        "Jumlah Provinsi": len(df_imputed),
        "Kategori Prioritas": "Acuan Nasional",
    }
    for col in feature_cols:
        national_row[col] = round(float(national_mean[col]), 2)
    mean_rows.append(national_row)

    df_cluster_means = pd.DataFrame(mean_rows)

    return df_result, df_cluster_means, profiles, label_map
