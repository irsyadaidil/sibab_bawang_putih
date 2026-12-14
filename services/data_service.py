import io
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openpyxl
import pandas as pd

from config import INDONESIAN_MONTHS
from database import get_connection


EXCEL_COL_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def idx_to_col_letter(idx: int) -> str:
    result = ""
    n = idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result = EXCEL_COL_LETTERS[rem] + result
    return result


def format_month_id(date_str: str) -> str:
    if not date_str:
        return "-"
    try:
        dt = pd.to_datetime(date_str)
        return f"{INDONESIAN_MONTHS[dt.month]} {dt.year}"
    except Exception:
        return str(date_str)


@dataclass
class ColumnCandidate:
    index: int
    letter: str
    header: str
    sample_values: List[Any]


@dataclass
class TableInspection:
    filename: str
    sheet_names: List[str]
    selected_sheet: Optional[str]
    columns: List[ColumnCandidate]
    raw_df: pd.DataFrame  # columns are integer indices 0..k-1
    suggested_mapping: Dict[str, Optional[int]]
    garlic_candidates: List[ColumnCandidate]
    is_garlic_ambiguous: bool
    missing_required: List[str]


@dataclass
class ValidationResult:
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    clean_df: Optional[pd.DataFrame] = None
    total_rows: int = 0
    start_period: Optional[str] = None
    end_period: Optional[str] = None
    missing_months: List[str] = field(default_factory=list)
    was_unsorted: bool = False


def get_excel_sheet_names(file_bytes: bytes) -> List[str]:
    wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
    try:
        return list(wb.sheetnames)
    finally:
        wb.close()


def _read_excel_raw(file_bytes: bytes, sheet_name: Optional[str] = None) -> Tuple[List[str], str, List[str], pd.DataFrame]:
    wb = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True)
    try:
        sheet_names = list(wb.sheetnames)
        if sheet_name and sheet_name in sheet_names:
            chosen = sheet_name
        elif "Dataset Asli" in sheet_names:
            chosen = "Dataset Asli"
        else:
            chosen = sheet_names[0]
        ws = wb[chosen]
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()

    # Strip completely empty trailing rows
    while rows and all(v is None or str(v).strip() == "" for v in rows[-1]):
        rows.pop()

    if not rows:
        return sheet_names, chosen, [], pd.DataFrame()

    raw_headers = [str(h).strip() if h is not None else f"Kolom_{idx_to_col_letter(i)}" for i, h in enumerate(rows[0])]
    # Trim trailing completely empty columns
    last_non_empty_col = len(raw_headers)
    while last_non_empty_col > 0:
        col_idx = last_non_empty_col - 1
        header_empty = raw_headers[col_idx].startswith("Kolom_")
        col_vals_empty = all(
            (len(r) <= col_idx or r[col_idx] is None or str(r[col_idx]).strip() == "")
            for r in rows[1:]
        )
        if header_empty and col_vals_empty:
            last_non_empty_col -= 1
        else:
            break

    raw_headers = raw_headers[:last_non_empty_col]
    data_rows = []
    for r in rows[1:]:
        padded = list(r[:last_non_empty_col]) + [None] * max(0, last_non_empty_col - len(r))
        if all(v is None or str(v).strip() == "" for v in padded):
            continue
        data_rows.append(padded)

    df = pd.DataFrame(data_rows, columns=list(range(len(raw_headers))))
    return sheet_names, chosen, raw_headers, df


def _read_csv_raw(file_bytes: bytes) -> Tuple[List[str], Optional[str], List[str], pd.DataFrame]:
    raw_df = pd.read_csv(io.BytesIO(file_bytes), header=None)
    raw_df = raw_df.dropna(how="all").reset_index(drop=True)
    if raw_df.empty:
        return [], None, [], pd.DataFrame()
    raw_headers = [
        str(h).strip() if pd.notna(h) and str(h).strip() != "" else f"Kolom_{idx_to_col_letter(i)}"
        for i, h in enumerate(raw_df.iloc[0].tolist())
    ]
    data_df = raw_df.iloc[1:].reset_index(drop=True)
    data_df.columns = list(range(len(raw_headers)))
    return [], None, raw_headers, data_df


def _norm_header(h: str) -> str:
    return " ".join(str(h).lower().strip().split())


def inspect_uploaded_file(file_bytes: bytes, filename: str, sheet_name: Optional[str] = None) -> TableInspection:
    ext = Path(filename).suffix.lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        sheet_names, selected_sheet, headers, raw_df = _read_excel_raw(file_bytes, sheet_name=sheet_name)
    elif ext == ".csv":
        sheet_names, selected_sheet, headers, raw_df = _read_csv_raw(file_bytes)
    else:
        raise ValueError(f"Format file tidak didukung: {ext}. Gunakan .xlsx atau .csv.")

    candidates: List[ColumnCandidate] = []
    for idx, h in enumerate(headers):
        samples = raw_df[idx].dropna().head(3).tolist() if idx in raw_df.columns else []
        candidates.append(
            ColumnCandidate(
                index=idx,
                letter=idx_to_col_letter(idx),
                header=h,
                sample_values=samples,
            )
        )

    def find_matches(keywords: List[str]) -> List[ColumnCandidate]:
        matched = []
        for c in candidates:
            nh = _norm_header(c.header)
            if any(k in nh for k in keywords):
                matched.append(c)
        return matched

    month_matches = find_matches(["month", "tanggal", "bulan", "periode", "date"])
    rain_matches = find_matches(["rainfall", "curah hujan"])
    garlic_matches = find_matches(["garlic price", "harga bawang putih", "bawang putih"])
    rainy_days_matches = find_matches(["rainy days", "hari hujan"])
    inflation_matches = find_matches(["inflation", "inflasi"])
    chili_matches = find_matches(["red chili", "cabai merah"])
    shallot_matches = find_matches(["shallot", "bawang merah"])

    # Pemetaan default penelitian: jika ada >1 kolom Garlic Price, pilih kolom F (indeks 5) jika ada,
    # jika tidak ada indeks 5, pilih kandidat terakhir.
    suggested_garlic_used: Optional[int] = None
    suggested_garlic_source: Optional[int] = None
    if len(garlic_matches) >= 2:
        col_f = [c for c in garlic_matches if c.index == 5]
        if col_f:
            suggested_garlic_used = col_f[0].index
            others = [c for c in garlic_matches if c.index != 5]
            suggested_garlic_source = others[0].index if others else None
        else:
            suggested_garlic_used = garlic_matches[-1].index
            suggested_garlic_source = garlic_matches[0].index
    elif len(garlic_matches) == 1:
        suggested_garlic_used = garlic_matches[0].index
        suggested_garlic_source = None

    suggested_mapping: Dict[str, Optional[int]] = {
        "month": month_matches[0].index if month_matches else None,
        "rainfall": rain_matches[0].index if rain_matches else None,
        "garlic_price_used": suggested_garlic_used,
        "garlic_price_source": suggested_garlic_source,
        "red_chili_price": chili_matches[0].index if chili_matches else None,
        "shallot_price": shallot_matches[0].index if shallot_matches else None,
        "rainy_days": rainy_days_matches[0].index if rainy_days_matches else None,
        "inflation": inflation_matches[0].index if inflation_matches else None,
    }

    required_labels = {
        "month": "Month (Tanggal/Bulan)",
        "rainfall": "Rainfall (mm)",
        "garlic_price_used": "Garlic Price (Rp) yang digunakan",
        "rainy_days": "Number of Rainy Days",
        "inflation": "Inflation",
    }
    missing_required = [label for key, label in required_labels.items() if suggested_mapping[key] is None]

    return TableInspection(
        filename=filename,
        sheet_names=sheet_names,
        selected_sheet=selected_sheet,
        columns=candidates,
        raw_df=raw_df,
        suggested_mapping=suggested_mapping,
        garlic_candidates=garlic_matches,
        is_garlic_ambiguous=len(garlic_matches) > 1,
        missing_required=missing_required,
    )


def _parse_month_value(val: Any) -> Optional[pd.Timestamp]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, (datetime, pd.Timestamp)):
        ts = pd.Timestamp(val)
        return pd.Timestamp(year=ts.year, month=ts.month, day=1)
    s = str(val).strip()
    if not s:
        return None
    # Support Indonesian month names if present
    id_map = {
        "januari": "01", "februari": "02", "maret": "03", "april": "04",
        "mei": "05", "juni": "06", "juli": "07", "agustus": "08",
        "september": "09", "oktober": "10", "november": "11", "desember": "12",
    }
    low = s.lower()
    for name, num in id_map.items():
        if name in low:
            low = low.replace(name, num)
            s = low
            break
    try:
        ts = pd.to_datetime(s, errors="raise")
        return pd.Timestamp(year=ts.year, month=ts.month, day=1)
    except Exception:
        return None


def _parse_numeric_value(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    s = str(val).strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def validate_and_normalize_dataframe(
    raw_df: pd.DataFrame,
    col_mapping: Dict[str, Optional[int]],
) -> ValidationResult:
    errors: List[str] = []
    warnings: List[str] = []

    if raw_df.empty:
        return ValidationResult(is_valid=False, errors=["Dataset kosong atau tidak memiliki baris data."])

    required_keys = ["month", "rainfall", "garlic_price_used", "rainy_days", "inflation"]
    for rk in required_keys:
        if col_mapping.get(rk) is None:
            errors.append(f"Pemetaan kolom wajib '{rk}' belum dipilih.")
    if errors:
        return ValidationResult(is_valid=False, errors=errors)

    selected_indices = [col_mapping[k] for k in required_keys]
    if len(set(selected_indices)) != len(selected_indices):
        errors.append("Kolom yang dipetakan untuk variabel wajib tidak boleh saling tumpang tindih.")
        return ValidationResult(is_valid=False, errors=errors)

    parsed_rows: List[Dict[str, Any]] = []
    invalid_date_rows: List[int] = []
    null_cells: List[str] = []
    invalid_numeric_cells: List[str] = []

    numeric_fields = [
        ("rainfall", "Rainfall (mm)", True),
        ("garlic_price_used", "Garlic Price (Digunakan)", True),
        ("rainy_days", "Number of Rainy Days", True),
        ("inflation", "Inflation", True),
        ("garlic_price_source", "Garlic Price (Kolom Pembanding)", False),
        ("red_chili_price", "Red Chili Price", False),
        ("shallot_price", "Shallot Price", False),
    ]

    for row_idx in range(len(raw_df)):
        excel_row_num = row_idx + 2
        row = raw_df.iloc[row_idx]

        raw_m = row[col_mapping["month"]]
        parsed_m = _parse_month_value(raw_m)
        if raw_m is None or (isinstance(raw_m, float) and pd.isna(raw_m)) or str(raw_m).strip() == "":
            null_cells.append(f"Baris {excel_row_num} (Month)")
        elif parsed_m is None:
            invalid_date_rows.append(excel_row_num)

        record: Dict[str, Any] = {"_row": excel_row_num, "month_ts": parsed_m}
        for field_key, label, is_req in numeric_fields:
            c_idx = col_mapping.get(field_key)
            if c_idx is None:
                record[field_key] = None
                continue
            raw_val = row[c_idx]
            if raw_val is None or (isinstance(raw_val, float) and pd.isna(raw_val)) or str(raw_val).strip() == "":
                if is_req:
                    null_cells.append(f"Baris {excel_row_num} ({label})")
                record[field_key] = None
            else:
                num_val = _parse_numeric_value(raw_val)
                if num_val is None:
                    invalid_numeric_cells.append(f"Baris {excel_row_num} ({label}: '{raw_val}')")
                    record[field_key] = None
                else:
                    record[field_key] = num_val

        parsed_rows.append(record)

    if null_cells:
        preview = ", ".join(null_cells[:10])
        more = f" (+{len(null_cells) - 10} lainnya)" if len(null_cells) > 10 else ""
        errors.append(f"Ditemukan nilai kosong pada kolom wajib: {preview}{more}.")

    if invalid_date_rows:
        preview = ", ".join(map(str, invalid_date_rows[:10]))
        more = f" (+{len(invalid_date_rows) - 10} baris lainnya)" if len(invalid_date_rows) > 10 else ""
        errors.append(f"Format tanggal/bulan tidak valid pada baris: {preview}{more}.")

    if invalid_numeric_cells:
        preview = ", ".join(invalid_numeric_cells[:10])
        more = f" (+{len(invalid_numeric_cells) - 10} lainnya)" if len(invalid_numeric_cells) > 10 else ""
        errors.append(f"Nilai numerik tidak dapat dibaca pada: {preview}{more}.")

    # Check duplicate dates and chronological order if all dates valid
    valid_dates = [r["month_ts"] for r in parsed_rows if r["month_ts"] is not None]
    if len(valid_dates) != len(set(valid_dates)):
        seen = set()
        dups = []
        for dt in valid_dates:
            s = dt.strftime("%Y-%m")
            if dt in seen and s not in dups:
                dups.append(s)
            seen.add(dt)
        errors.append(f"Ditemukan tanggal duplikat pada bulan: {', '.join(dups[:10])}.")

    if errors:
        return ValidationResult(is_valid=False, errors=errors, warnings=warnings)

    clean_df = pd.DataFrame(parsed_rows)
    # Check chronological order
    was_unsorted = not clean_df["month_ts"].is_monotonic_increasing
    if was_unsorted:
        warnings.append(
            "Urutan tanggal pada file sumber tidak berurutan secara kronologis. "
            "Sistem akan mengurutkan data berdasarkan bulan & tahun saat disimpan."
        )
        clean_df = clean_df.sort_values("month_ts").reset_index(drop=True)

    # Check missing months in sequence
    missing_months: List[str] = []
    min_dt = clean_df["month_ts"].min()
    max_dt = clean_df["month_ts"].max()
    expected_range = pd.date_range(start=min_dt, end=max_dt, freq="MS")
    existing_set = set(clean_df["month_ts"].tolist())
    for exp in expected_range:
        if exp not in existing_set:
            missing_months.append(exp.strftime("%Y-%m"))

    if missing_months:
        preview = ", ".join(missing_months[:12])
        more = f" (+{len(missing_months) - 12} bulan lainnya)" if len(missing_months) > 12 else ""
        warnings.append(
            f"Terdapat jeda/bulan yang hilang dalam rentang dataset: {preview}{more}. "
            "Harap periksa kelengkapan data sebelum preprocessing."
        )

    # Check non-positive prices warning
    if (clean_df["garlic_price_used"] <= 0).any():
        warnings.append("Terdapat nilai Harga Bawang Putih <= 0. Periksa kembali kewajaran data.")

    clean_df["month"] = clean_df["month_ts"].dt.strftime("%Y-%m-%d")
    clean_df = clean_df[
        [
            "month",
            "rainfall",
            "garlic_price_source",
            "garlic_price_used",
            "red_chili_price",
            "shallot_price",
            "rainy_days",
            "inflation",
        ]
    ].reset_index(drop=True)

    return ValidationResult(
        is_valid=True,
        errors=[],
        warnings=warnings,
        clean_df=clean_df,
        total_rows=len(clean_df),
        start_period=clean_df["month"].iloc[0],
        end_period=clean_df["month"].iloc[-1],
        missing_months=missing_months,
        was_unsorted=was_unsorted,
    )


def invalidate_dataset_artifacts(dataset_id: int, db_path: Optional[Path] = None) -> None:
    """Hapus hasil preprocessing dan tandai model run sebagai usang saat dataset berubah."""
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM preprocessing_results WHERE dataset_id = ?", (dataset_id,))
        cur.execute("UPDATE model_runs SET is_outdated = 1 WHERE dataset_id = ?", (dataset_id,))
        conn.commit()
    finally:
        conn.close()


def _refresh_dataset_metadata(conn, dataset_id: int) -> None:
    row = conn.execute(
        """
        SELECT COUNT(*) AS cnt, MIN(month) AS start_p, MAX(month) AS end_p
        FROM garlic_data WHERE dataset_id = ?
        """,
        (dataset_id,),
    ).fetchone()
    conn.execute(
        """
        UPDATE datasets
        SET total_rows = ?, start_period = ?, end_period = ?
        WHERE id = ?
        """,
        (row["cnt"], row["start_p"], row["end_p"], dataset_id),
    )


def create_dataset_with_rows(
    dataset_name: str,
    clean_df: pd.DataFrame,
    activate: bool = True,
    notes: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        if activate:
            cur.execute("UPDATE datasets SET is_active = 0")

        now_str = datetime.now().isoformat(timespec="seconds")
        df_sorted = clean_df.sort_values("month").reset_index(drop=True)
        start_p = str(df_sorted["month"].iloc[0]) if not df_sorted.empty else None
        end_p = str(df_sorted["month"].iloc[-1]) if not df_sorted.empty else None

        cur.execute(
            """
            INSERT INTO datasets (dataset_name, upload_date, start_period, end_period, total_rows, is_active, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (dataset_name, now_str, start_p, end_p, len(df_sorted), 1 if activate else 0, notes),
        )
        dataset_id = cur.lastrowid

        records = [
            (
                dataset_id,
                str(r["month"]),
                float(r["rainfall"]),
                float(r["garlic_price_source"]) if pd.notna(r["garlic_price_source"]) else None,
                float(r["garlic_price_used"]),
                float(r["red_chili_price"]) if pd.notna(r["red_chili_price"]) else None,
                float(r["shallot_price"]) if pd.notna(r["shallot_price"]) else None,
                float(r["rainy_days"]),
                float(r["inflation"]),
            )
            for _, r in df_sorted.iterrows()
        ]
        cur.executemany(
            """
            INSERT INTO garlic_data (
                dataset_id, month, rainfall, garlic_price_source,
                garlic_price_used, red_chili_price, shallot_price, rainy_days, inflation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.commit()
        return int(dataset_id)
    finally:
        conn.close()


def append_rows_to_dataset(
    dataset_id: int,
    clean_df: pd.DataFrame,
    overwrite_duplicates: bool = False,
    db_path: Optional[Path] = None,
) -> Tuple[int, int]:
    """Tambahkan data baru ke dataset yang sudah ada. Mengembalikan (inserted_count, updated_count)."""
    conn = get_connection(db_path)
    inserted = 0
    updated = 0
    try:
        cur = conn.cursor()
        existing = {
            r["month"]: r["id"]
            for r in cur.execute("SELECT id, month FROM garlic_data WHERE dataset_id = ?", (dataset_id,)).fetchall()
        }

        dup_months = [str(m) for m in clean_df["month"].tolist() if str(m) in existing]
        if dup_months and not overwrite_duplicates:
            raise ValueError(
                f"Tanggal duplikat ditemukan terhadap dataset aktif: {', '.join(dup_months[:10])}. "
                "Aktifkan opsi timpa atau hapus data duplikat terlebih dahulu."
            )

        for _, r in clean_df.iterrows():
            m_str = str(r["month"])
            vals = (
                float(r["rainfall"]),
                float(r["garlic_price_source"]) if pd.notna(r["garlic_price_source"]) else None,
                float(r["garlic_price_used"]),
                float(r["red_chili_price"]) if pd.notna(r["red_chili_price"]) else None,
                float(r["shallot_price"]) if pd.notna(r["shallot_price"]) else None,
                float(r["rainy_days"]),
                float(r["inflation"]),
            )
            if m_str in existing:
                cur.execute(
                    """
                    UPDATE garlic_data
                    SET rainfall = ?, garlic_price_source = ?, garlic_price_used = ?,
                        red_chili_price = ?, shallot_price = ?, rainy_days = ?, inflation = ?
                    WHERE id = ?
                    """,
                    (*vals, existing[m_str]),
                )
                updated += 1
            else:
                cur.execute(
                    """
                    INSERT INTO garlic_data (
                        dataset_id, month, rainfall, garlic_price_source,
                        garlic_price_used, red_chili_price, shallot_price, rainy_days, inflation
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (dataset_id, m_str, *vals),
                )
                inserted += 1

        _refresh_dataset_metadata(conn, dataset_id)
        conn.commit()
    finally:
        conn.close()

    invalidate_dataset_artifacts(dataset_id, db_path=db_path)
    return inserted, updated


def list_datasets(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM datasets ORDER BY is_active DESC, id DESC").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_active_dataset(db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM datasets WHERE is_active = 1 ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def set_active_dataset(dataset_id: int, db_path: Optional[Path] = None) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute("UPDATE datasets SET is_active = 0")
        conn.execute("UPDATE datasets SET is_active = 1 WHERE id = ?", (dataset_id,))
        conn.commit()
    finally:
        conn.close()


def delete_dataset(dataset_id: int, db_path: Optional[Path] = None) -> None:
    conn = get_connection(db_path)
    try:
        was_active = conn.execute("SELECT is_active FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        if was_active and was_active["is_active"] == 1:
            nxt = conn.execute("SELECT id FROM datasets ORDER BY id DESC LIMIT 1").fetchone()
            if nxt:
                conn.execute("UPDATE datasets SET is_active = 1 WHERE id = ?", (nxt["id"],))
        conn.commit()
    finally:
        conn.close()


def get_dataset_rows(
    dataset_id: int,
    search: str = "",
    year_filter: Optional[int] = None,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        query = "SELECT * FROM garlic_data WHERE dataset_id = ?"
        params: List[Any] = [dataset_id]
        if year_filter is not None:
            query += " AND substr(month, 1, 4) = ?"
            params.append(str(year_filter))
        query += " ORDER BY month ASC"
        df = pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()

    if not df.empty:
        df["month_label"] = df["month"].apply(format_month_id)
        if search.strip():
            q = search.strip().lower()
            mask = (
                df["month"].str.lower().str.contains(q, na=False)
                | df["month_label"].str.lower().str.contains(q, na=False)
                | df["garlic_price_used"].astype(str).str.contains(q, na=False)
            )
            df = df[mask].reset_index(drop=True)
    return df


def add_single_row(dataset_id: int, row_data: Dict[str, Any], db_path: Optional[Path] = None) -> int:
    month_ts = _parse_month_value(row_data.get("month"))
    if month_ts is None:
        raise ValueError("Format tanggal/bulan tidak valid.")
    month_str = month_ts.strftime("%Y-%m-%d")

    rainfall = _parse_numeric_value(row_data.get("rainfall"))
    garlic_used = _parse_numeric_value(row_data.get("garlic_price_used"))
    rainy_days = _parse_numeric_value(row_data.get("rainy_days"))
    inflation = _parse_numeric_value(row_data.get("inflation"))

    if any(v is None for v in (rainfall, garlic_used, rainy_days, inflation)):
        raise ValueError("Field wajib (Harga Bawang Putih, Curah Hujan, Hari Hujan, Inflasi) harus berupa angka valid.")

    garlic_src = _parse_numeric_value(row_data.get("garlic_price_source"))
    red_chili = _parse_numeric_value(row_data.get("red_chili_price"))
    shallot = _parse_numeric_value(row_data.get("shallot_price"))

    conn = get_connection(db_path)
    try:
        dup = conn.execute(
            "SELECT id FROM garlic_data WHERE dataset_id = ? AND month = ?",
            (dataset_id, month_str),
        ).fetchone()
        if dup:
            raise ValueError(f"Data untuk bulan {format_month_id(month_str)} sudah ada dalam dataset.")

        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO garlic_data (
                dataset_id, month, rainfall, garlic_price_source,
                garlic_price_used, red_chili_price, shallot_price, rainy_days, inflation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (dataset_id, month_str, rainfall, garlic_src, garlic_used, red_chili, shallot, rainy_days, inflation),
        )
        new_id = cur.lastrowid
        _refresh_dataset_metadata(conn, dataset_id)
        conn.commit()
    finally:
        conn.close()

    invalidate_dataset_artifacts(dataset_id, db_path=db_path)
    return int(new_id)


def update_single_row(row_id: int, row_data: Dict[str, Any], db_path: Optional[Path] = None) -> None:
    month_ts = _parse_month_value(row_data.get("month"))
    if month_ts is None:
        raise ValueError("Format tanggal/bulan tidak valid.")
    month_str = month_ts.strftime("%Y-%m-%d")

    rainfall = _parse_numeric_value(row_data.get("rainfall"))
    garlic_used = _parse_numeric_value(row_data.get("garlic_price_used"))
    rainy_days = _parse_numeric_value(row_data.get("rainy_days"))
    inflation = _parse_numeric_value(row_data.get("inflation"))

    if any(v is None for v in (rainfall, garlic_used, rainy_days, inflation)):
        raise ValueError("Field wajib (Harga Bawang Putih, Curah Hujan, Hari Hujan, Inflasi) harus berupa angka valid.")

    garlic_src = _parse_numeric_value(row_data.get("garlic_price_source"))
    red_chili = _parse_numeric_value(row_data.get("red_chili_price"))
    shallot = _parse_numeric_value(row_data.get("shallot_price"))

    conn = get_connection(db_path)
    try:
        existing = conn.execute("SELECT dataset_id FROM garlic_data WHERE id = ?", (row_id,)).fetchone()
        if not existing:
            raise ValueError("Baris data tidak ditemukan.")
        dataset_id = existing["dataset_id"]

        dup = conn.execute(
            "SELECT id FROM garlic_data WHERE dataset_id = ? AND month = ? AND id != ?",
            (dataset_id, month_str, row_id),
        ).fetchone()
        if dup:
            raise ValueError(f"Tanggal {format_month_id(month_str)} sudah digunakan oleh baris lain.")

        conn.execute(
            """
            UPDATE garlic_data
            SET month = ?, rainfall = ?, garlic_price_source = ?, garlic_price_used = ?,
                red_chili_price = ?, shallot_price = ?, rainy_days = ?, inflation = ?
            WHERE id = ?
            """,
            (month_str, rainfall, garlic_src, garlic_used, red_chili, shallot, rainy_days, inflation, row_id),
        )
        _refresh_dataset_metadata(conn, dataset_id)
        conn.commit()
    finally:
        conn.close()

    invalidate_dataset_artifacts(dataset_id, db_path=db_path)


def delete_rows(dataset_id: int, row_ids: List[int], db_path: Optional[Path] = None) -> int:
    if not row_ids:
        return 0
    conn = get_connection(db_path)
    try:
        placeholders = ",".join("?" for _ in row_ids)
        cur = conn.execute(
            f"DELETE FROM garlic_data WHERE dataset_id = ? AND id IN ({placeholders})",
            [dataset_id, *row_ids],
        )
        deleted = cur.rowcount
        _refresh_dataset_metadata(conn, dataset_id)
        conn.commit()
    finally:
        conn.close()

    invalidate_dataset_artifacts(dataset_id, db_path=db_path)
    return int(deleted)


def create_empty_dataset(dataset_name: str, db_path: Optional[Path] = None) -> int:
    conn = get_connection(db_path)
    try:
        conn.execute("UPDATE datasets SET is_active = 0")
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO datasets (dataset_name, upload_date, start_period, end_period, total_rows, is_active, notes)
            VALUES (?, ?, NULL, NULL, 0, 1, 'Dataset manual')
            """,
            (dataset_name, datetime.now().isoformat(timespec="seconds")),
        )
        dataset_id = cur.lastrowid
        conn.commit()
        return int(dataset_id)
    finally:
        conn.close()
