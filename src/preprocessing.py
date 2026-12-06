"""Modul pra-pemrosesan dataset kasus penyakit BPS 2025 (Python + NumPy ringan untuk Vercel).

Mencakup pemuatan data CSV/Excel, konversi nilai kosong BPS ('—'),
ringkasan kualitas data (missing value, duplikat, noise, outlier IQR),
statistik deskriptif, imputasi (Median/Mean), dan normalisasi (StandardScaler/MinMaxScaler).
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

PROVINCE_COL = "Provinsi"

FEATURE_COLS = [
    "Angka Penemuan TBC (%)",
    "Angka Keberhasilan Pengobatan TBC (%)",
    "HIV/AIDS Kasus Baru",
    "Penemuan Kasus Baru Kusta (per 100.000 Penduduk)",
    "Angka Kesakitan Malaria (per 1.000 Penduduk)",
    "Angka Kesakitan DBD (per 100.000 Penduduk)",
]

SHORT_LABELS = {
    "Angka Penemuan TBC (%)": "Penemuan TBC (%)",
    "Angka Keberhasilan Pengobatan TBC (%)": "Keberhasilan TBC (%)",
    "HIV/AIDS Kasus Baru": "HIV/AIDS Baru",
    "Penemuan Kasus Baru Kusta (per 100.000 Penduduk)": "Kusta (/100rb)",
    "Angka Kesakitan Malaria (per 1.000 Penduduk)": "Malaria (/1rb)",
    "Angka Kesakitan DBD (per 100.000 Penduduk)": "DBD (/100rb)",
}

MISSING_TOKENS = {"—", "–", "-", "--", "...", "", "nan", "na", "n/a", "null", "none"}


@dataclass
class PreprocessingResult:
    """Hasil lengkap pra-pemrosesan dataset untuk tahap clustering."""

    province_col: str
    feature_cols: list[str]
    provinces: list[str]
    raw_rows: list[dict[str, str]]
    X_parsed: np.ndarray
    X_imputed: np.ndarray
    X_scaled: np.ndarray
    missing_mask: np.ndarray
    imputation_values: dict[str, float]
    imputation_method: str
    scaler_method: str
    summary_table: list[dict[str, object]]
    descriptive_stats: list[dict[str, object]]
    boxplot_series: list[dict[str, object]]


def _parse_single_value(val: object) -> float:
    """Konversi nilai string/angka BPS ke float (menangani '—' dan koma desimal)."""
    if val is None:
        return float("nan")
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val)

    text = str(val).strip()
    if text.lower() in MISSING_TOKENS:
        return float("nan")

    if "," in text and "." in text:
        text = text.replace(".", "").replace(",", ".")
    elif "," in text:
        text = text.replace(",", ".")

    text = text.replace("%", "").replace(" ", "")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _detect_csv_delimiter(sample_text: str) -> str:
    """Deteksi pemisah kolom CSV (koma atau titik koma khas Excel Indonesia)."""
    first_line = sample_text.splitlines()[0] if sample_text.splitlines() else ""
    if first_line.count(";") > first_line.count(","):
        return ";"
    return ","


def load_dataset_from_bytes(
    raw_bytes: bytes, filename: str = "dataset.csv"
) -> tuple[list[str], list[dict[str, str]]]:
    """Memuat dataset dari bytes file CSV atau Excel (.xlsx)."""
    ext = Path(filename).suffix.lower()

    if ext in {".xlsx", ".xls"}:
        wb = load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        ws = wb.active
        all_rows = list(ws.iter_rows(values_only=True))
        wb.close()
        if not all_rows:
            return [], []
        headers = [str(h).strip() if h is not None else "" for h in all_rows[0]]
        headers = [h for h in headers if h != ""]
        rows: list[dict[str, str]] = []
        for raw_row in all_rows[1:]:
            if all(cell is None or str(cell).strip() == "" for cell in raw_row):
                continue
            row_dict = {}
            for idx, col in enumerate(headers):
                cell_val = raw_row[idx] if idx < len(raw_row) else ""
                row_dict[col] = "" if cell_val is None else str(cell_val).strip()
            rows.append(row_dict)
        return headers, rows

    text = raw_bytes.decode("utf-8-sig", errors="replace")
    delimiter = _detect_csv_delimiter(text)
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        return [], []

    headers = [str(col).strip() for col in reader.fieldnames if col is not None and str(col).strip()]
    rows = []
    for raw_row in reader:
        cleaned = {
            str(k).strip(): ("" if v is None else str(v).strip())
            for k, v in raw_row.items()
            if k is not None and str(k).strip()
        }
        if any(val != "" for val in cleaned.values()):
            rows.append(cleaned)
    return headers, rows


def load_dataset_from_path(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    """Memuat dataset dari path file lokal."""
    file_path = Path(path)
    return load_dataset_from_bytes(file_path.read_bytes(), filename=file_path.name)


def detect_columns(headers: list[str]) -> tuple[str, list[str]]:
    """Mendeteksi kolom provinsi dan daftar kolom fitur numerik."""
    province_col = PROVINCE_COL if PROVINCE_COL in headers else headers[0]
    if all(col in headers for col in FEATURE_COLS):
        feature_cols = list(FEATURE_COLS)
    else:
        feature_cols = [col for col in headers if col != province_col]
    return province_col, feature_cols


def count_iqr_outliers(values: np.ndarray) -> int:
    """Menghitung jumlah outlier dengan metode Interquartile Range (1.5 x IQR)."""
    clean = values[~np.isnan(values)]
    if len(clean) < 4:
        return 0
    q1, q3 = np.percentile(clean, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return 0
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return int(np.sum((clean < lower) | (clean > upper)))


def _build_summary_and_stats(
    provinces: list[str],
    X_parsed: np.ndarray,
    province_col: str,
    feature_cols: list[str],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Membangun Tabel 3.1 Ringkasan Data, Statistik Deskriptif, dan data Boxplot."""
    n_rows = len(provinces)
    prov_missing = sum(1 for p in provinces if not p or p.lower() in MISSING_TOKENS)
    prov_dup = n_rows - len(set(provinces))

    summary_table: list[dict[str, object]] = [
        {
            "no": 1,
            "attribute": province_col,
            "instances": n_rows,
            "dtype": "String",
            "missing": f"Ada ({prov_missing})" if prov_missing > 0 else "Tidak Ada (0)",
            "missing_count": prov_missing,
            "duplicate": f"Ada ({prov_dup})" if prov_dup > 0 else "Tidak Ada (0)",
            "noise": "Tidak Ada",
            "outlier": "Tidak Ada",
        }
    ]

    descriptive_stats: list[dict[str, object]] = []
    boxplot_series: list[dict[str, object]] = []

    for idx, col in enumerate(feature_cols):
        col_vals = X_parsed[:, idx]
        valid_mask = ~np.isnan(col_vals)
        clean = col_vals[valid_mask]
        missing_count = int(np.sum(~valid_mask))
        outliers = count_iqr_outliers(col_vals)
        noise_count = int(np.sum(clean < 0))
        is_integer = len(clean) > 0 and bool(np.all(np.isclose(clean % 1, 0)))
        dtype_label = "Integer" if is_integer and "HIV" in col else "Float"

        summary_table.append(
            {
                "no": idx + 2,
                "attribute": col,
                "instances": n_rows,
                "dtype": dtype_label,
                "missing": f"Ada ({missing_count})" if missing_count > 0 else "Tidak Ada (0)",
                "missing_count": missing_count,
                "duplicate": "Tidak Ada (0)",
                "noise": f"Ada ({noise_count})" if noise_count > 0 else "Tidak Ada",
                "outlier": f"Ada ({outliers})" if outliers > 0 else "Tidak Ada (0)",
            }
        )

        if len(clean) > 0:
            q25, med, q75 = np.percentile(clean, [25, 50, 75])
            std_val = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
            descriptive_stats.append(
                {
                    "attribute": col,
                    "short_label": SHORT_LABELS.get(col, col),
                    "count": int(len(clean)),
                    "mean": round(float(np.mean(clean)), 2),
                    "std": round(std_val, 2),
                    "min": round(float(np.min(clean)), 2),
                    "q25": round(float(q25), 2),
                    "median": round(float(med), 2),
                    "q75": round(float(q75), 2),
                    "max": round(float(np.max(clean)), 2),
                }
            )
            valid_provinces = [provinces[i] for i in range(n_rows) if valid_mask[i]]
            boxplot_series.append(
                {
                    "attribute": col,
                    "short_label": SHORT_LABELS.get(col, col),
                    "values": [round(float(v), 4) for v in clean.tolist()],
                    "provinces": valid_provinces,
                    "outlier_count": outliers,
                }
            )

    return summary_table, descriptive_stats, boxplot_series


def preprocess_data(
    headers: list[str],
    raw_rows: list[dict[str, str]],
    imputation_method: str = "median",
    scaler_method: str = "standard",
) -> PreprocessingResult:
    """Menjalankan pipeline pra-pemrosesan: parsing, imputasi (Median/Mean), & normalisasi."""
    if not headers or not raw_rows:
        raise ValueError("Dataset kosong atau tidak memiliki header yang valid.")

    province_col, feature_cols = detect_columns(headers)
    filtered_rows = [
        r for r in raw_rows if r.get(province_col, "").strip() not in {"", "nan", "None"}
    ]
    if len(filtered_rows) < 3 or len(feature_cols) < 2:
        raise ValueError("Dataset minimal harus memiliki 3 provinsi dan 2 indikator penyakit.")

    provinces = [r[province_col].strip() for r in filtered_rows]
    n_rows = len(filtered_rows)
    n_cols = len(feature_cols)

    X_parsed = np.empty((n_rows, n_cols), dtype=float)
    for i, row in enumerate(filtered_rows):
        for j, col in enumerate(feature_cols):
            X_parsed[i, j] = _parse_single_value(row.get(col, ""))

    missing_mask = np.isnan(X_parsed)

    # 1. Imputasi Missing Value (Median / Mean)
    strategy = "median" if imputation_method.lower() == "median" else "mean"
    X_imputed = X_parsed.copy()
    imputation_values: dict[str, float] = {}

    for j, col in enumerate(feature_cols):
        col_vals = X_parsed[:, j]
        valid = col_vals[~np.isnan(col_vals)]
        if len(valid) == 0:
            fill_val = 0.0
        elif strategy == "median":
            fill_val = float(np.median(valid))
        else:
            fill_val = float(np.mean(valid))
        imputation_values[col] = fill_val
        X_imputed[missing_mask[:, j], j] = fill_val

    # 2. Normalisasi Fitur (StandardScaler / MinMaxScaler)
    if scaler_method.lower() == "minmax":
        scaler_name = "MinMaxScaler"
        xmin = np.min(X_imputed, axis=0)
        xmax = np.max(X_imputed, axis=0)
        span = np.where((xmax - xmin) == 0, 1.0, xmax - xmin)
        X_scaled = (X_imputed - xmin) / span
    else:
        scaler_name = "StandardScaler"
        means = np.mean(X_imputed, axis=0)
        stds = np.std(X_imputed, axis=0, ddof=0)
        stds = np.where(stds == 0, 1.0, stds)
        X_scaled = (X_imputed - means) / stds

    summary_table, descriptive_stats, boxplot_series = _build_summary_and_stats(
        provinces, X_parsed, province_col, feature_cols
    )

    return PreprocessingResult(
        province_col=province_col,
        feature_cols=feature_cols,
        provinces=provinces,
        raw_rows=filtered_rows,
        X_parsed=X_parsed,
        X_imputed=X_imputed,
        X_scaled=X_scaled,
        missing_mask=missing_mask,
        imputation_values=imputation_values,
        imputation_method=strategy.capitalize(),
        scaler_method=scaler_name,
        summary_table=summary_table,
        descriptive_stats=descriptive_stats,
        boxplot_series=boxplot_series,
    )
