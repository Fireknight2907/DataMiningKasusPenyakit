"""Modul interpretasi cluster & rekomendasi prioritas program kesehatan (Python + NumPy)."""

from __future__ import annotations

import numpy as np

from src.geo_coords import PROVINCE_COORDS, get_cluster_color

# Atribut dengan arah risiko terbalik: nilai RENDAH menandakan RISIKO TINGGI
INVERSE_RISK_FEATURES = {
    "Angka Keberhasilan Pengobatan TBC (%)",
}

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
    provinces: list[str],
    X_imputed: np.ndarray,
    labels: np.ndarray,
    feature_cols: list[str],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[int, int]]:
    """Menganalisis karakteristik tiap cluster dan mengurutkannya dari risiko tertinggi.

    Returns:
        province_records: Daftar dict hasil cluster untuk setiap provinsi.
        cluster_means_table: Tabel rata-rata fitur per cluster + baris rata-rata nasional.
        profiles: Daftar profil prioritas & rekomendasi program kesehatan per cluster.
        label_map: Pemetaan label asli (0..K-1) -> Cluster ID terurut (1..K).
    """
    national_mean = np.mean(X_imputed, axis=0)
    national_std = np.std(X_imputed, axis=0, ddof=0)
    national_std = np.where(national_std == 0, 1.0, national_std)

    min_vals = np.min(X_imputed, axis=0)
    max_vals = np.max(X_imputed, axis=0)
    span_vals = np.where((max_vals - min_vals) == 0, 1.0, max_vals - min_vals)

    raw_clusters = sorted(int(c) for c in np.unique(labels))
    temp_entries = []

    for raw_c in raw_clusters:
        idx_mask = np.where(labels == raw_c)[0]
        c_matrix = X_imputed[idx_mask]
        c_mean = np.mean(c_matrix, axis=0)

        z_scores: dict[str, float] = {}
        mean_values: dict[str, float] = {}
        norm_values: dict[str, float] = {}
        risk_components: list[float] = []

        for j, col in enumerate(feature_cols):
            z = float((c_mean[j] - national_mean[j]) / national_std[j])
            z_scores[col] = round(z, 3)
            mean_values[col] = round(float(c_mean[j]), 2)
            norm_values[col] = round(float((c_mean[j] - min_vals[j]) / span_vals[j]), 4)
            risk_contribution = -z if col in INVERSE_RISK_FEATURES else z
            risk_components.append(risk_contribution)

        risk_score = float(0.6 * np.mean(risk_components) + 0.4 * np.max(risk_components))
        temp_entries.append(
            {
                "raw_label": raw_c,
                "provinces": sorted(provinces[i] for i in idx_mask),
                "mean_values": mean_values,
                "z_scores": z_scores,
                "norm_values": norm_values,
                "risk_score": round(risk_score, 3),
            }
        )

    temp_entries.sort(key=lambda item: item["risk_score"], reverse=True)

    total_clusters = len(temp_entries)
    label_map: dict[int, int] = {}
    profiles: list[dict[str, object]] = []

    for rank, entry in enumerate(temp_entries, start=1):
        raw_label = entry["raw_label"]
        label_map[raw_label] = rank
        priority_level, badge_color = _assign_priority_level(rank, total_clusters)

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
            {
                "cluster_id": rank,
                "original_label": raw_label,
                "priority_rank": rank,
                "priority_level": priority_level,
                "badge_color": badge_color,
                "cluster_color": get_cluster_color(rank),
                "profile_title": profile_title,
                "province_count": len(entry["provinces"]),
                "provinces": entry["provinces"],
                "risk_score": entry["risk_score"],
                "dominant_issues": dominant_issues,
                "recommendations": recommendations,
                "mean_values": entry["mean_values"],
                "z_scores": entry["z_scores"],
                "norm_values": entry["norm_values"],
            }
        )

    profile_by_id = {p["cluster_id"]: p for p in profiles}
    province_records: list[dict[str, object]] = []
    for i, prov in enumerate(provinces):
        cid = label_map[int(labels[i])]
        prof = profile_by_id[cid]
        coords = PROVINCE_COORDS.get(prov.strip())
        rec: dict[str, object] = {
            "province": prov,
            "cluster": cid,
            "cluster_label": f"Cluster {cid}",
            "cluster_color": prof["cluster_color"],
            "priority_level": prof["priority_level"],
            "profile_title": prof["profile_title"],
            "lat": coords[0] if coords else None,
            "lon": coords[1] if coords else None,
            "values": {col: round(float(X_imputed[i, j]), 2) for j, col in enumerate(feature_cols)},
        }
        province_records.append(rec)

    cluster_means_table: list[dict[str, object]] = []
    for p in profiles:
        row: dict[str, object] = {
            "cluster": f"Cluster {p['cluster_id']}",
            "count": p["province_count"],
            "priority": p["priority_level"],
            "values": p["mean_values"],
        }
        cluster_means_table.append(row)

    cluster_means_table.append(
        {
            "cluster": "Rata-rata Nasional",
            "count": len(provinces),
            "priority": "Acuan Nasional",
            "values": {col: round(float(national_mean[j]), 2) for j, col in enumerate(feature_cols)},
        }
    )

    return province_records, cluster_means_table, profiles, label_map
