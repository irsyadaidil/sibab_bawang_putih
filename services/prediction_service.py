from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from config import BENCHMARK_TOLERANCE, INDONESIAN_MONTHS, WORKBOOK_2024_BENCHMARK
from database import get_connection
from services.data_service import format_month_id, get_dataset_rows
from services.preprocessing_service import get_preprocessing_results, run_preprocessing
from services.random_forest_service import (
    FEATURE_COLS,
    get_latest_model_run,
    get_model_run_by_id,
    resolve_model_path,
    run_training_and_testing,
)


def _get_or_train_valid_model(
    dataset_id: int,
    model_run_id: Optional[int] = None,
    model_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], RandomForestRegressor]:
    if model_run_id is not None:
        run_info = get_model_run_by_id(model_run_id, db_path=db_path)
        if not run_info or run_info["dataset_id"] != dataset_id or run_info["is_outdated"] == 1:
            run_info = None
    else:
        run_info = get_latest_model_run(dataset_id, require_tested=True, require_valid=True, db_path=db_path)

    if run_info is None:
        run_info = run_training_and_testing(dataset_id=dataset_id, model_dir=model_dir, db_path=db_path)

    full_path = resolve_model_path(run_info.get("full_model_path"), model_dir=model_dir)
    if not full_path.exists():
        prep_df = get_preprocessing_results(dataset_id, db_path=db_path)
        if prep_df.empty:
            prep_df = run_preprocessing(dataset_id, db_path=db_path)["df"]
        rf_full = RandomForestRegressor(
            n_estimators=int(run_info["n_estimators"]),
            max_depth=int(run_info["max_depth"]) if run_info["max_depth"] is not None else None,
            min_samples_split=int(run_info["min_samples_split"]),
            min_samples_leaf=int(run_info["min_samples_leaf"]),
            random_state=int(run_info["random_state"]),
        )
        rf_full.fit(prep_df[FEATURE_COLS].values, prep_df["y"].values)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(rf_full, full_path)
        return run_info, rf_full

    rf_full = joblib.load(full_path)
    return run_info, rf_full


def compute_historical_monthly_assumptions(dataset_id: int, db_path: Optional[Path] = None) -> pd.DataFrame:
    """Menghitung rata-rata historis per bulan kalender (1-12) untuk Rainfall, Rainy Days, dan Inflation."""
    raw_df = get_dataset_rows(dataset_id, db_path=db_path)
    if raw_df.empty:
        raise ValueError("Dataset kosong. Unggah atau tambahkan data terlebih dahulu.")
    raw_df["month_ts"] = pd.to_datetime(raw_df["month"])
    raw_df["month_num"] = raw_df["month_ts"].dt.month
    grouped = (
        raw_df.groupby("month_num", as_index=False)[["rainfall", "rainy_days", "inflation"]]
        .mean()
        .sort_values("month_num")
    )
    grouped["month_name"] = grouped["month_num"].map(INDONESIAN_MONTHS)
    return grouped


def predict_single_month(
    dataset_id: int,
    input_price: float,
    rainfall: float,
    rainy_days: float,
    inflation: float,
    target_month_str: str,
    feature_month_str: Optional[str] = None,
    input_source: str = "Input manual",
    model_run_id: Optional[int] = None,
    model_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    target_ts = pd.to_datetime(target_month_str)
    target_month_norm = pd.Timestamp(year=target_ts.year, month=target_ts.month, day=1).strftime("%Y-%m-%d")
    target_month_num = int(target_ts.month)

    run_info, rf_full = _get_or_train_valid_model(
        dataset_id=dataset_id,
        model_run_id=model_run_id,
        model_dir=model_dir,
        db_path=db_path,
    )

    X = np.array([[float(input_price), float(rainfall), float(rainy_days), float(inflation), target_month_num]])
    pred_price = float(rf_full.predict(X)[0])

    batch_id = f"single_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}"
    now_str = datetime.now().isoformat(timespec="seconds")

    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO prediction_results (
                model_run_id, batch_id, prediction_type, assumption_method,
                feature_month, prediction_month, target_month_number,
                predicted_price, input_price, rainfall, rainy_days, inflation,
                input_source, created_at
            ) VALUES (?, ?, 'single', 'Input manual', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(run_info["id"]),
                batch_id,
                feature_month_str,
                target_month_norm,
                target_month_num,
                pred_price,
                float(input_price),
                float(rainfall),
                float(rainy_days),
                float(inflation),
                input_source,
                now_str,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "batch_id": batch_id,
        "model_run": run_info,
        "prediction_month": target_month_norm,
        "prediction_month_label": format_month_id(target_month_norm),
        "target_month_number": target_month_num,
        "predicted_price": pred_price,
        "input_price": float(input_price),
        "rainfall": float(rainfall),
        "rainy_days": float(rainy_days),
        "inflation": float(inflation),
        "input_source": input_source,
        "created_at": now_str,
    }


def build_default_12m_assumptions(
    dataset_id: int,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Menghasilkan tabel fitur awal untuk 12 bulan ke depan setelah bulan terakhir dataset.
    Bulan target ke-1 memakai data aktual bulan terakhir dataset.
    Bulan target ke-2..12 memakai rata-rata historis bulan fitur (t).
    """
    raw_df = get_dataset_rows(dataset_id, db_path=db_path)
    if raw_df.empty:
        raise ValueError("Dataset kosong.")
    raw_df["month_ts"] = pd.to_datetime(raw_df["month"])
    raw_df = raw_df.sort_values("month_ts").reset_index(drop=True)

    hist_df = compute_historical_monthly_assumptions(dataset_id, db_path=db_path).set_index("month_num")
    last_row = raw_df.iloc[-1]
    last_ts = last_row["month_ts"]

    rows = []
    for step in range(12):
        feature_ts = last_ts + pd.DateOffset(months=step)
        target_ts = last_ts + pd.DateOffset(months=step + 1)
        if step == 0:
            rain = float(last_row["rainfall"])
            days = float(last_row["rainy_days"])
            inf = float(last_row["inflation"])
            src = f"Data aktual {format_month_id(last_row['month'])}"
        else:
            fm = int(feature_ts.month)
            rain = float(hist_df.loc[fm, "rainfall"])
            days = float(hist_df.loc[fm, "rainy_days"])
            inf = float(hist_df.loc[fm, "inflation"])
            src = f"Rata-rata historis bulan {fm} ({INDONESIAN_MONTHS[fm]})"

        rows.append(
            {
                "step": step + 1,
                "target_month": target_ts.strftime("%Y-%m-%d"),
                "target_month_label": format_month_id(target_ts.strftime("%Y-%m-%d")),
                "feature_month": feature_ts.strftime("%Y-%m-%d"),
                "feature_month_label": format_month_id(feature_ts.strftime("%Y-%m-%d")),
                "target_month_number": int(target_ts.month),
                "rainfall": rain,
                "rainy_days": days,
                "inflation": inf,
                "input_source": src,
            }
        )
    return pd.DataFrame(rows)


def predict_recursive_12_months(
    dataset_id: int,
    assumption_method: str = "Rata-rata historis",
    custom_assumptions_df: Optional[pd.DataFrame] = None,
    model_run_id: Optional[int] = None,
    model_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Melakukan prediksi berantai (recursive forecasting) 12 bulan ke depan:
    1. Ambil harga bawang putih aktual bulan terakhir dataset sebagai X1 langkah pertama.
    2. Jalankan Random Forest (dilatih pada seluruh pasangan preprocessing dataset aktif).
    3. Gunakan hasil prediksi sebagai X1 untuk bulan berikutnya, ulangi 12 bulan.
    """
    raw_df = get_dataset_rows(dataset_id, db_path=db_path)
    if len(raw_df) < 2:
        raise ValueError("Dataset minimal memiliki 2 baris untuk prediksi berantai.")

    raw_df["month_ts"] = pd.to_datetime(raw_df["month"])
    raw_df = raw_df.sort_values("month_ts").reset_index(drop=True)
    last_row = raw_df.iloc[-1]

    run_info, rf_full = _get_or_train_valid_model(
        dataset_id=dataset_id,
        model_run_id=model_run_id,
        model_dir=model_dir,
        db_path=db_path,
    )

    if custom_assumptions_df is not None and not custom_assumptions_df.empty:
        assumptions_df = custom_assumptions_df.copy().reset_index(drop=True)
        if len(assumptions_df) != 12:
            raise ValueError("Tabel asumsi harus berisi tepat 12 baris untuk prediksi 12 bulan.")
    else:
        assumptions_df = build_default_12m_assumptions(dataset_id, db_path=db_path)

    batch_id = f"multi12_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}"
    now_str = datetime.now().isoformat(timespec="seconds")

    cur_price = float(last_row["garlic_price_used"])
    results: List[Dict[str, Any]] = []
    db_rows = []

    for idx in range(12):
        arow = assumptions_df.iloc[idx]
        target_m = str(arow["target_month"])
        feature_m = str(arow["feature_month"])
        target_num = int(arow["target_month_number"])
        rain = float(arow["rainfall"])
        days = float(arow["rainy_days"])
        inf = float(arow["inflation"])
        src = str(arow["input_source"])

        X = np.array([[cur_price, rain, days, inf, target_num]])
        pred_price = float(rf_full.predict(X)[0])

        row_dict = {
            "step": idx + 1,
            "prediction_month": target_m,
            "prediction_month_label": format_month_id(target_m),
            "feature_month": feature_m,
            "feature_month_label": format_month_id(feature_m),
            "input_price": cur_price,
            "rainfall": rain,
            "rainy_days": days,
            "inflation": inf,
            "target_month_number": target_num,
            "predicted_price": pred_price,
            "input_source": src,
        }
        results.append(row_dict)

        db_rows.append(
            (
                int(run_info["id"]),
                batch_id,
                "recursive_12m",
                assumption_method,
                feature_m,
                target_m,
                target_num,
                pred_price,
                cur_price,
                rain,
                days,
                inf,
                src,
                now_str,
            )
        )

        cur_price = pred_price

    conn = get_connection(db_path)
    try:
        conn.executemany(
            """
            INSERT INTO prediction_results (
                model_run_id, batch_id, prediction_type, assumption_method,
                feature_month, prediction_month, target_month_number,
                predicted_price, input_price, rainfall, rainy_days, inflation,
                input_source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            db_rows,
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "batch_id": batch_id,
        "model_run": run_info,
        "assumption_method": assumption_method,
        "created_at": now_str,
        "results_df": pd.DataFrame(results),
    }


def compare_2024_with_workbook(results_df: pd.DataFrame, tolerance: float = BENCHMARK_TOLERANCE) -> Dict[str, Any]:
    rows = []
    all_matched = True
    for _, r in results_df.iterrows():
        m_num = int(r["target_month_number"])
        pred_val = float(r["predicted_price"])
        ref_val = WORKBOOK_2024_BENCHMARK.get(m_num)
        diff = abs(pred_val - ref_val) if ref_val is not None else None
        matched = diff <= tolerance if diff is not None else False
        if not matched:
            all_matched = False
        rows.append(
            {
                "Bulan": r["prediction_month_label"],
                "Prediksi Sistem (Rp)": pred_val,
                "Acuan Workbook (Rp)": ref_val,
                "Selisih Absolut": diff,
                "Sesuai": matched,
            }
        )
    return {"all_matched": all_matched, "comparison_df": pd.DataFrame(rows)}


def list_prediction_batches(dataset_id: Optional[int] = None, db_path: Optional[Path] = None) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        where_clause = "WHERE mr.dataset_id = ?" if dataset_id is not None else ""
        params = [dataset_id] if dataset_id is not None else []
        query = f"""
            SELECT
                pr.batch_id,
                pr.prediction_type,
                pr.assumption_method,
                pr.created_at,
                MIN(pr.prediction_month) AS start_month,
                MAX(pr.prediction_month) AS end_month,
                COUNT(*) AS total_months,
                AVG(pr.predicted_price) AS avg_predicted_price,
                mr.id AS model_run_id,
                mr.model_name,
                mr.n_estimators,
                mr.max_depth,
                mr.min_samples_split,
                mr.min_samples_leaf,
                mr.random_state,
                d.id AS dataset_id,
                d.dataset_name
            FROM prediction_results pr
            JOIN model_runs mr ON mr.id = pr.model_run_id
            JOIN datasets d ON d.id = mr.dataset_id
            {where_clause}
            GROUP BY pr.batch_id
            ORDER BY pr.created_at DESC, MAX(pr.id) DESC
        """
        df = pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()
    return df


def get_prediction_batch_details(batch_id: str, db_path: Optional[Path] = None) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT pr.*, mr.model_name, mr.n_estimators, mr.max_depth,
                   mr.min_samples_split, mr.min_samples_leaf, mr.random_state,
                   d.dataset_name
            FROM prediction_results pr
            JOIN model_runs mr ON mr.id = pr.model_run_id
            JOIN datasets d ON d.id = mr.dataset_id
            WHERE pr.batch_id = ?
            ORDER BY pr.prediction_month ASC, pr.id ASC
            """,
            conn,
            params=[batch_id],
        )
    finally:
        conn.close()
    if not df.empty:
        df["prediction_month_label"] = df["prediction_month"].apply(format_month_id)
        df["feature_month_label"] = df["feature_month"].apply(lambda x: format_month_id(x) if x else "-")
    return df


def delete_prediction_batch(batch_id: str, db_path: Optional[Path] = None) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute("DELETE FROM prediction_results WHERE batch_id = ?", (batch_id,))
        conn.commit()
        return int(cur.rowcount)
    finally:
        conn.close()


def get_total_prediction_count(dataset_id: Optional[int] = None, db_path: Optional[Path] = None) -> int:
    conn = get_connection(db_path)
    try:
        if dataset_id is not None:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM prediction_results pr
                JOIN model_runs mr ON mr.id = pr.model_run_id
                WHERE mr.dataset_id = ?
                """,
                (dataset_id,),
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM prediction_results").fetchone()
        return int(row["cnt"]) if row else 0
    finally:
        conn.close()
