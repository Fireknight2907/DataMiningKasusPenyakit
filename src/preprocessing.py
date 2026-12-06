"""Modul pra-pemrosesan dataset kasus penyakit BPS 2025.

Mencakup pemuatan data CSV/Excel, konversi nilai kosong BPS ('—'),
ringkasan kualitas data (missing value, duplikat, outlier IQR),
imputasi (Median/Mean), serta normalisasi (StandardScaler/MinMaxScaler).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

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
    """Wadah hasil pra-pemrosesan data untuk tahap clustering."""

    df_raw: pd.DataFrame
    df_parsed: pd.DataFrame
    df_imputed: pd.DataFrame
    df_scaled: pd.DataFrame
    X_scaled: np.ndarray
    feature_cols: list[str]
    province_col: str
    missing_mask: pd.DataFrame
    imputation_values: dict[str, float]
    imputation_method: str
    scaler_method: str
    scaler: StandardScaler | MinMaxScaler


def _parse_single_value(val: object) -> float:
    """Konversi nilai string/angka BPS ke float (menangani '—' dan koma desimal)."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val)

    text = str(val).strip()
    if text.lower() in MISSING_TOKENS:
        return np.nan

    # Tangani format desimal koma khas Indonesia (misal "4,32" -> "4.32")
    # Jika terdapat titik dan koma sekaligus (misal "1.234,56"), hapus titik ribuan dulu.
    if "," in text and "." in text:
        text = text.replace(".", "").replace(",", ".")
    elif "," in text:
        text = text.replace(",", ".")

    text = text.replace("%", "").replace(" ", "")
    try:
        return float(text)
    except ValueError:
        return np.nan


def load_dataset(source: str | Path | BinaryIO, filename: str | None = None) -> pd.DataFrame:
    """Memuat dataset dari file CSV atau Excel."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        ext = path.suffix.lower()
        if ext in {".xlsx", ".xls"}:
            df = pd.read_excel(path, dtype=str)
        else:
            df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    else:
        ext = Path(filename or "").suffix.lower()
        if ext in {".xlsx", ".xls"}:
            df = pd.read_excel(source, dtype=str)
        else:
            df = pd.read_csv(source, dtype=str, encoding="utf-8-sig")

    # Bersihkan spasi berlebih pada nama kolom dan teks provinsi
    df.columns = [str(col).strip() for col in df.columns]
    if PROVINCE_COL in df.columns:
        df[PROVINCE_COL] = df[PROVINCE_COL].astype(str).str.strip()
        df = df[df[PROVINCE_COL].ne("") & df[PROVINCE_COL].ne("nan")].reset_index(drop=True)
    return df


def detect_columns(df: pd.DataFrame) -> tuple[str, list[str]]:
    """Mendeteksi kolom provinsi dan kolom fitur numerik dari dataframe."""
    province_col = PROVINCE_COL if PROVINCE_COL in df.columns else df.columns[0]

    if all(col in df.columns for col in FEATURE_COLS):
        feature_cols = list(FEATURE_COLS)
    else:
        feature_cols = [col for col in df.columns if col != province_col]

    return province_col, feature_cols


def parse_numeric_dataframe(
    df_raw: pd.DataFrame, province_col: str, feature_cols: list[str]
) -> pd.DataFrame:
    """Mengonversi kolom fitur menjadi numerik (float) dengan NaN pada missing value."""
    df_parsed = pd.DataFrame()
    df_parsed[province_col] = df_raw[province_col].astype(str).str.strip()
    for col in feature_cols:
        df_parsed[col] = df_raw[col].apply(_parse_single_value).astype(float)
    return df_parsed


def count_iqr_outliers(series: pd.Series) -> int:
    """Menghitung jumlah outlier menggunakan metode Interquartile Range (1.5 x IQR)."""
    clean = series.dropna()
    if len(clean) < 4:
        return 0
    q1 = clean.quantile(0.25)
    q3 = clean.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return int(((clean < lower) | (clean > upper)).sum())


def summarize_dataset(
    df_raw: pd.DataFrame,
    df_parsed: pd.DataFrame,
    province_col: str,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Membuat tabel ringkasan data seperti Tabel 3.1 pada proposal."""
    rows = []

    # Baris 1: Provinsi
    prov_missing = int(df_raw[province_col].isna().sum())
    prov_dup = int(df_raw[province_col].duplicated().sum())
    rows.append(
        {
            "No": 1,
            "Nama Atribut": province_col,
            "Jumlah Instance": len(df_raw),
            "Tipe Data": "String",
            "Missing Value": f"Ada ({prov_missing})" if prov_missing > 0 else "Tidak Ada (0)",
            "Duplicate Data": f"Ada ({prov_dup})" if prov_dup > 0 else "Tidak Ada (0)",
            "Noise": "Tidak Ada",
            "Outlier (IQR)": "Tidak Ada",
        }
    )

    # Baris berikutnya: Fitur penyakit
    for idx, col in enumerate(feature_cols, start=2):
        series = df_parsed[col]
        missing_count = int(series.isna().sum())
        non_null = series.dropna()
        is_integer = len(non_null) > 0 and bool(np.all(np.isclose(non_null % 1, 0)))
        dtype_label = "Integer" if is_integer and "HIV" in col else "Float"
        outliers = count_iqr_outliers(series)

        # Deteksi noise sederhana (nilai negatif tidak valid untuk angka kasus/persentase)
        noise_count = int((non_null < 0).sum())

        rows.append(
            {
                "No": idx,
                "Nama Atribut": col,
                "Jumlah Instance": len(df_parsed),
                "Tipe Data": dtype_label,
                "Missing Value": f"Ada ({missing_count})" if missing_count > 0 else "Tidak Ada (0)",
                "Duplicate Data": "Tidak Ada (0)",
                "Noise": f"Ada ({noise_count})" if noise_count > 0 else "Tidak Ada",
                "Outlier (IQR)": f"Ada ({outliers})" if outliers > 0 else "Tidak Ada (0)",
            }
        )

    return pd.DataFrame(rows)


def preprocess_data(
    df_raw: pd.DataFrame,
    imputation_method: str = "median",
    scaler_method: str = "standard",
) -> PreprocessingResult:
    """Menjalankan pipeline lengkap pra-pemrosesan: parsing, imputasi, dan normalisasi."""
    province_col, feature_cols = detect_columns(df_raw)
    df_parsed = parse_numeric_dataframe(df_raw, province_col, feature_cols)
    missing_mask = df_parsed[feature_cols].isna()

    # 1. Imputasi Missing Value (Median disarankan karena terdapat outlier ekstrem)
    strategy = "median" if imputation_method.lower() == "median" else "mean"
    imputer = SimpleImputer(strategy=strategy)
    imputed_array = imputer.fit_transform(df_parsed[feature_cols])

    df_imputed = df_parsed.copy()
    df_imputed[feature_cols] = imputed_array
    imputation_values = {
        col: float(val) for col, val in zip(feature_cols, imputer.statistics_)
    }

    # 2. Normalisasi Fitur (StandardScaler atau MinMaxScaler)
    if scaler_method.lower() == "minmax":
        scaler: StandardScaler | MinMaxScaler = MinMaxScaler()
        scaler_name = "MinMaxScaler"
    else:
        scaler = StandardScaler()
        scaler_name = "StandardScaler"

    X_scaled = scaler.fit_transform(df_imputed[feature_cols])
    df_scaled = pd.DataFrame(X_scaled, columns=feature_cols)
    df_scaled.insert(0, province_col, df_imputed[province_col].values)

    return PreprocessingResult(
        df_raw=df_raw.copy(),
        df_parsed=df_parsed,
        df_imputed=df_imputed,
        df_scaled=df_scaled,
        X_scaled=X_scaled,
        feature_cols=feature_cols,
        province_col=province_col,
        missing_mask=missing_mask,
        imputation_values=imputation_values,
        imputation_method=strategy.capitalize(),
        scaler_method=scaler_name,
        scaler=scaler,
    )
