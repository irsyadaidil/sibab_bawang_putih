from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from database import get_connection
from services.data_service import format_month_id


def run_preprocessing(dataset_id: int, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Membentuk pasangan data bulan t dan t+1 sesuai workbook penelitian:
    X1 = Garlic Price (t), X2 = Rainfall (t), X3 = Rainy Days (t),
    X4 = Inflation (t), X5 = Nomor bulan target (t+1), Y = Garlic Price (t+1).
    """
    conn = get_connection(db_path)
    try:
        raw_df = pd.read_sql_query(
            "SELECT * FROM garlic_data WHERE dataset_id = ? ORDER BY month ASC",
            conn,
            params=[dataset_id],
        )
        if len(raw_df) < 2:
            raise ValueError("Minimal diperlukan 2 baris data bulanan untuk membentuk pasangan preprocessing (t dan t+1).")

        raw_df["month_ts"] = pd.to_datetime(raw_df["month"])
        raw_df = raw_df.sort_values("month_ts").reset_index(drop=True)

        pairs = []
        gaps = []
        for i in range(len(raw_df) - 1):
            cur = raw_df.iloc[i]
            nxt = raw_df.iloc[i + 1]
            expected_next = cur["month_ts"] + pd.DateOffset(months=1)
            if nxt["month_ts"] != expected_next:
                gaps.append(f"{cur['month'][:7]} -> {nxt['month'][:7]}")

            pairs.append(
                (
                    dataset_id,
                    str(cur["month"]),
                    str(nxt["month"]),
                    float(cur["garlic_price_used"]),
                    float(cur["rainfall"]),
                    float(cur["rainy_days"]),
                    float(cur["inflation"]),
                    int(nxt["month_ts"].month),
                    float(nxt["garlic_price_used"]),
                )
            )

        cur_db = conn.cursor()
        cur_db.execute("DELETE FROM preprocessing_results WHERE dataset_id = ?", (dataset_id,))
        cur_db.executemany(
            """
            INSERT INTO preprocessing_results (
                dataset_id, feature_month, target_month, x1, x2, x3, x4, x5, y
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            pairs,
        )
        conn.commit()
    finally:
        conn.close()

    prep_df = get_preprocessing_results(dataset_id, db_path=db_path)
    return {
        "raw_count": len(raw_df),
        "preprocessed_count": len(prep_df),
        "gaps": gaps,
        "df": prep_df,
    }


def get_preprocessing_results(dataset_id: int, db_path: Optional[Path] = None) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(
            "SELECT * FROM preprocessing_results WHERE dataset_id = ? ORDER BY target_month ASC",
            conn,
            params=[dataset_id],
        )
    finally:
        conn.close()

    if not df.empty:
        df["feature_month_label"] = df["feature_month"].apply(format_month_id)
        df["target_month_label"] = df["target_month"].apply(format_month_id)
    return df
