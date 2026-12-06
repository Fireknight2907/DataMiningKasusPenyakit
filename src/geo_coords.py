"""Koordinat geografis 38 Provinsi Indonesia (termasuk 4 DOB Papua) dan palet warna cluster."""

from __future__ import annotations

CLUSTER_PALETTE = [
    "#DC2626",  # Cluster 1 (Prioritas Utama - Merah)
    "#EA580C",  # Cluster 2 (Oranye)
    "#2563EB",  # Cluster 3 (Biru)
    "#059669",  # Cluster 4 (Hijau)
    "#7C3AED",  # Cluster 5 (Ungu)
    "#0891B2",  # Cluster 6 (Cyan)
    "#CA8A04",  # Cluster 7 (Amber)
    "#DB2777",  # Cluster 8 (Pink)
    "#4F46E5",  # Cluster 9 (Indigo)
    "#475569",  # Cluster 10 (Slate)
]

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


def get_cluster_color(cluster_id: int) -> str:
    """Mengembalikan kode warna hex yang konsisten untuk Cluster 1..K."""
    return CLUSTER_PALETTE[(cluster_id - 1) % len(CLUSTER_PALETTE)]
