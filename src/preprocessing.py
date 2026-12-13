"""Pra-pemrosesan data kasus penyakit BPS 2025 (imputasi & normalisasi)."""

from __future__ import annotations

import csv
import io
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
    "HIV/AIDS Kasus Baru": "HIV/AIDS",
    "Penemuan Kasus Baru Kusta (per 100.000 Penduduk)": "Kusta (/100rb)",
    "Angka Kesakitan Malaria (per 1.000 Penduduk)": "Malaria (/1rb)",
    "Angka Kesakitan DBD (per 100.000 Penduduk)": "DBD (/100rb)",
}

MISSING_TOKENS = {"—", "–", "-", "--", "...", "", "nan", "na", "n/a", "null"}


def _to_float(val: object) -> float:
    """Ubah teks angka BPS menjadi float; simbol kosong ('—') menjadi NaN."""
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

    try:
        return float(text.replace("%", "").replace(" ", ""))
    except ValueError:
        return float("nan")


def load_dataset(raw_bytes: bytes, filename: str = "dataset.csv") -> tuple[list[str], list[dict[str, str]]]:
    """Membaca file CSV atau Excel (.xlsx)."""
    if Path(filename).suffix.lower() in {".xlsx", ".xls"}:
        wb = load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        rows_raw = list(wb.active.iter_rows(values_only=True))
        wb.close()
        if not rows_raw:
            return [], []
        headers = [str(h).strip() for h in rows_raw[0] if h is not None and str(h).strip()]
        rows = []
        for r in rows_raw[1:]:
            if all(c is None or str(c).strip() == "" for c in r):
                continue
            rows.append({headers[i]: ("" if i >= len(r) or r[i] is None else str(r[i]).strip()) for i in range(len(headers))})
        return headers, rows

    text = raw_bytes.decode("utf-8-sig", errors="replace")
    first_line = text.splitlines()[0] if text.splitlines() else ""
    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    headers = [c.strip() for c in (reader.fieldnames or []) if c and c.strip()]
    rows = []
    for r in reader:
        cleaned = {k.strip(): ("" if v is None else str(v).strip()) for k, v in r.items() if k and k.strip()}
        if any(cleaned.values()):
            rows.append(cleaned)
    return headers, rows


def preprocess_data(
    headers: list[str],
    raw_rows: list[dict[str, str]],
    imputation_method: str = "median",
    scaler_method: str = "standard",
) -> dict[str, object]:
    """Jalankan tahap parsing, imputasi missing value, dan normalisasi fitur."""
    province_col = PROVINCE_COL if PROVINCE_COL in headers else headers[0]
    feature_cols = list(FEATURE_COLS) if all(c in headers for c in FEATURE_COLS) else [c for c in headers if c != province_col]

    valid_rows = [r for r in raw_rows if r.get(province_col, "").strip() not in {"", "nan"}]
    if len(valid_rows) < 3 or len(feature_cols) < 2:
        raise ValueError("Dataset minimal harus memiliki 3 provinsi dan 2 kolom angka.")

    provinces = [r[province_col].strip() for r in valid_rows]
    X_parsed = np.array([[_to_float(r.get(c, "")) for c in feature_cols] for r in valid_rows], dtype=float)
    missing_mask = np.isnan(X_parsed)

    # 1. Imputasi Missing Value (Median / Mean)
    strategy = "median" if imputation_method.lower() == "median" else "mean"
    X_imputed = X_parsed.copy()
    imputation_values: dict[str, float] = {}
    for j, col in enumerate(feature_cols):
        valid = X_parsed[~missing_mask[:, j], j]
        fill_val = 0.0 if len(valid) == 0 else float(np.median(valid) if strategy == "median" else np.mean(valid))
        imputation_values[col] = round(fill_val, 2)
        X_imputed[missing_mask[:, j], j] = fill_val

    # 2. Normalisasi Fitur (StandardScaler / MinMaxScaler)
    if scaler_method.lower() == "minmax":
        scaler_name = "MinMaxScaler"
        xmin, xmax = X_imputed.min(axis=0), X_imputed.max(axis=0)
        span = np.where((xmax - xmin) == 0, 1.0, xmax - xmin)
        X_scaled = (X_imputed - xmin) / span
    else:
        scaler_name = "StandardScaler"
        mean, std = X_imputed.mean(axis=0), X_imputed.std(axis=0, ddof=0)
        std = np.where(std == 0, 1.0, std)
        X_scaled = (X_imputed - mean) / std

    # Ringkasan missing value & outlier (IQR) per kolom
    summary = []
    for j, col in enumerate(feature_cols):
        valid = X_parsed[~missing_mask[:, j], j]
        outliers = 0
        if len(valid) >= 4:
            q1, q3 = np.percentile(valid, [25, 75])
            iqr = q3 - q1
            if iqr > 0:
                outliers = int(np.sum((valid < q1 - 1.5 * iqr) | (valid > q3 + 1.5 * iqr)))
        summary.append(
            {
                "attribute": col,
                "short_label": SHORT_LABELS.get(col, col),
                "missing": int(missing_mask[:, j].sum()),
                "outliers": outliers,
                "fill_value": imputation_values[col],
            }
        )

    return {
        "province_col": province_col,
        "feature_cols": feature_cols,
        "provinces": provinces,
        "raw_rows": valid_rows,
        "X_imputed": X_imputed,
        "X_scaled": X_scaled,
        "missing_mask": missing_mask,
        "imputation_method": strategy.capitalize(),
        "scaler_method": scaler_name,
        "summary": summary,
    }
