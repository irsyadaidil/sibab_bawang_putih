from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from config import DEFAULT_TEST_MONTHS, MODEL_STORAGE_DIR, RESEARCH_RF_PARAMS
from database import get_connection
from services.data_service import format_month_id
from services.evaluation_service import compute_regression_metrics
from services.preprocessing_service import get_preprocessing_results, run_preprocessing

FEATURE_COLS = ["x1", "x2", "x3", "x4", "x5"]


def resolve_model_path(stored_path: Optional[str], model_dir: Optional[Path] = None) -> Path:
    """Resolve model path across Windows/Linux environments (e.g. local Windows -> Streamlit Cloud Linux)."""
    target_dir = Path(model_dir) if model_dir is not None else MODEL_STORAGE_DIR
    if not stored_path:
        return target_dir / "missing_model.joblib"
    direct = Path(stored_path)
    if direct.exists():
        return direct
    filename = PureWindowsPath(stored_path).name if "\\" in stored_path else PurePosixPath(stored_path).name
    return target_dir / filename


def list_model_configs(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM model_configs ORDER BY is_research_default DESC, id ASC").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_selected_model_config(db_path: Optional[Path] = None) -> Dict[str, Any]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM model_configs WHERE is_selected = 1 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT * FROM model_configs WHERE is_research_default = 1 LIMIT 1"
            ).fetchone()
        return dict(row) if row else {"config_name": "Default Penelitian", "is_research_default": 1, **RESEARCH_RF_PARAMS}
    finally:
        conn.close()


def select_model_config(config_id: int, db_path: Optional[Path] = None) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute("UPDATE model_configs SET is_selected = 0")
        conn.execute("UPDATE model_configs SET is_selected = 1 WHERE id = ?", (config_id,))
        conn.commit()
    finally:
        conn.close()


def create_experiment_config(
    config_name: str,
    n_estimators: int,
    max_depth: Optional[int],
    min_samples_split: int,
    min_samples_leaf: int,
    random_state: int,
    select_after_create: bool = True,
    db_path: Optional[Path] = None,
) -> int:
    conn = get_connection(db_path)
    try:
        if select_after_create:
            conn.execute("UPDATE model_configs SET is_selected = 0")
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO model_configs (
                config_name, is_research_default, is_selected,
                n_estimators, max_depth, min_samples_split, min_samples_leaf, random_state, created_at
            ) VALUES (?, 0, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                config_name,
                1 if select_after_create else 0,
                int(n_estimators),
                int(max_depth) if max_depth is not None else None,
                int(min_samples_split),
                int(min_samples_leaf),
                int(random_state),
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        new_id = cur.lastrowid
        conn.commit()
        return int(new_id)
    finally:
        conn.close()


def determine_chronological_split(total_rows: int, requested_test_size: Optional[int] = None) -> Tuple[int, int]:
    if total_rows < 4:
        raise ValueError("Minimal diperlukan 4 baris data preprocessing untuk membagi training dan testing.")
    if requested_test_size is not None:
        test_size = int(requested_test_size)
        if test_size < 1 or test_size >= total_rows:
            raise ValueError(f"Jumlah data testing harus antara 1 dan {total_rows - 1}.")
        return total_rows - test_size, test_size

    if total_rows >= 36:
        test_size = DEFAULT_TEST_MONTHS
    else:
        test_size = max(1, round(total_rows * 0.25))
    return total_rows - test_size, test_size


def _is_research_params(params: Dict[str, Any]) -> bool:
    return (
        int(params["n_estimators"]) == RESEARCH_RF_PARAMS["n_estimators"]
        and params.get("max_depth") == RESEARCH_RF_PARAMS["max_depth"]
        and int(params["min_samples_split"]) == RESEARCH_RF_PARAMS["min_samples_split"]
        and int(params["min_samples_leaf"]) == RESEARCH_RF_PARAMS["min_samples_leaf"]
        and int(params["random_state"]) == RESEARCH_RF_PARAMS["random_state"]
    )


def run_training(
    dataset_id: int,
    params: Optional[Dict[str, Any]] = None,
    requested_test_size: Optional[int] = None,
    model_name: Optional[str] = None,
    model_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Melatih RandomForestRegressor pada data training (pembagian kronologis)
    dan model penuh pada seluruh pasangan preprocessing untuk prediksi masa depan.
    """
    prep_df = get_preprocessing_results(dataset_id, db_path=db_path)
    if prep_df.empty:
        prep_res = run_preprocessing(dataset_id, db_path=db_path)
        prep_df = prep_res["df"]

    prep_df = prep_df.sort_values("target_month").reset_index(drop=True)
    train_size, test_size = determine_chronological_split(len(prep_df), requested_test_size)

    if params is None:
        cfg = get_selected_model_config(db_path=db_path)
        params = {
            "n_estimators": int(cfg["n_estimators"]),
            "max_depth": int(cfg["max_depth"]) if cfg["max_depth"] is not None else None,
            "min_samples_split": int(cfg["min_samples_split"]),
            "min_samples_leaf": int(cfg["min_samples_leaf"]),
            "random_state": int(cfg["random_state"]),
        }
        if model_name is None:
            model_name = cfg.get("config_name", "Random Forest Regression")

    is_research = 1 if _is_research_params(params) else 0
    if model_name is None:
        model_name = "Random Forest Regression (Penelitian)" if is_research else "Random Forest Regression (Eksperimen)"

    train_df = prep_df.iloc[:train_size].reset_index(drop=True)
    test_df = prep_df.iloc[train_size:].reset_index(drop=True)

    rf_eval = RandomForestRegressor(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]) if params.get("max_depth") is not None else None,
        min_samples_split=int(params["min_samples_split"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        random_state=int(params["random_state"]),
    )
    rf_eval.fit(train_df[FEATURE_COLS].values, train_df["y"].values)

    # Model penuh dilatih pada seluruh data preprocessing untuk prediksi 1 bulan & 12 bulan ke depan
    rf_full = RandomForestRegressor(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]) if params.get("max_depth") is not None else None,
        min_samples_split=int(params["min_samples_split"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        random_state=int(params["random_state"]),
    )
    rf_full.fit(prep_df[FEATURE_COLS].values, prep_df["y"].values)

    storage_dir = Path(model_dir) if model_dir is not None else MODEL_STORAGE_DIR
    storage_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    eval_path = storage_dir / f"rf_eval_ds{dataset_id}_{ts_tag}.joblib"
    full_path = storage_dir / f"rf_full_ds{dataset_id}_{ts_tag}.joblib"
    joblib.dump(rf_eval, eval_path)
    joblib.dump(rf_full, full_path)

    now_str = datetime.now().isoformat(timespec="seconds")
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO model_runs (
                dataset_id, model_name, is_research_default,
                n_estimators, max_depth, min_samples_split, min_samples_leaf, random_state,
                train_size, test_size, mae, rmse, r2,
                baseline_mae, baseline_rmse, baseline_r2,
                eval_model_path, full_model_path, is_outdated, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, ?, ?, 0, ?)
            """,
            (
                dataset_id,
                model_name,
                is_research,
                int(params["n_estimators"]),
                int(params["max_depth"]) if params.get("max_depth") is not None else None,
                int(params["min_samples_split"]),
                int(params["min_samples_leaf"]),
                int(params["random_state"]),
                train_size,
                test_size,
                str(eval_path),
                str(full_path),
                now_str,
            ),
        )
        model_run_id = cur.lastrowid

        rows_to_insert = []
        for split_label, sub_df in [("Training", train_df), ("Testing", test_df)]:
            for _, r in sub_df.iterrows():
                rows_to_insert.append(
                    (
                        model_run_id,
                        str(r["feature_month"]),
                        str(r["target_month"]),
                        split_label,
                        float(r["x1"]),
                        float(r["x2"]),
                        float(r["x3"]),
                        float(r["x4"]),
                        int(r["x5"]),
                        float(r["y"]),
                        None,
                        None,
                        None,
                        None,
                    )
                )

        cur.executemany(
            """
            INSERT INTO testing_predictions (
                model_run_id, feature_month, target_month, split_set,
                x1, x2, x3, x4, x5, actual_price,
                rf_prediction, naive_prediction, rf_abs_error, naive_abs_error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        conn.commit()
    finally:
        conn.close()

    return get_model_run_by_id(int(model_run_id), db_path=db_path)


def run_testing(model_run_id: int, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Menjalankan pengujian model pada data Testing dan menghitung metrik evaluasi."""
    run_info = get_model_run_by_id(model_run_id, db_path=db_path)
    if not run_info:
        raise ValueError("Model run tidak ditemukan.")

    eval_path = resolve_model_path(run_info.get("eval_model_path"))
    if not eval_path.exists():
        raise FileNotFoundError(f"File model evaluasi tidak ditemukan: {eval_path}")

    rf_eval: RandomForestRegressor = joblib.load(eval_path)

    conn = get_connection(db_path)
    try:
        test_df = pd.read_sql_query(
            """
            SELECT * FROM testing_predictions
            WHERE model_run_id = ? AND split_set = 'Testing'
            ORDER BY target_month ASC
            """,
            conn,
            params=[model_run_id],
        )
        if test_df.empty:
            raise ValueError("Data testing tidak ditemukan untuk model run ini.")

        X_test = test_df[FEATURE_COLS].values
        y_true = test_df["actual_price"].values
        y_pred_rf = rf_eval.predict(X_test)
        y_pred_naive = test_df["x1"].values

        rf_metrics = compute_regression_metrics(y_true, y_pred_rf)
        naive_metrics = compute_regression_metrics(y_true, y_pred_naive)

        cur = conn.cursor()
        for idx, r in test_df.iterrows():
            rf_p = float(y_pred_rf[idx])
            nv_p = float(y_pred_naive[idx])
            act = float(y_true[idx])
            cur.execute(
                """
                UPDATE testing_predictions
                SET rf_prediction = ?, naive_prediction = ?,
                    rf_abs_error = ?, naive_abs_error = ?
                WHERE id = ?
                """,
                (rf_p, nv_p, abs(act - rf_p), abs(act - nv_p), int(r["id"])),
            )

        cur.execute(
            """
            UPDATE model_runs
            SET mae = ?, rmse = ?, r2 = ?,
                baseline_mae = ?, baseline_rmse = ?, baseline_r2 = ?
            WHERE id = ?
            """,
            (
                rf_metrics["mae"],
                rf_metrics["rmse"],
                rf_metrics["r2"],
                naive_metrics["mae"],
                naive_metrics["rmse"],
                naive_metrics["r2"],
                model_run_id,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return get_model_run_by_id(model_run_id, db_path=db_path)


def run_training_and_testing(
    dataset_id: int,
    params: Optional[Dict[str, Any]] = None,
    requested_test_size: Optional[int] = None,
    model_name: Optional[str] = None,
    model_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    trained = run_training(
        dataset_id=dataset_id,
        params=params,
        requested_test_size=requested_test_size,
        model_name=model_name,
        model_dir=model_dir,
        db_path=db_path,
    )
    return run_testing(int(trained["id"]), db_path=db_path)


def get_model_run_by_id(model_run_id: int, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT mr.*, d.dataset_name
            FROM model_runs mr
            JOIN datasets d ON d.id = mr.dataset_id
            WHERE mr.id = ?
            """,
            (model_run_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_latest_model_run(
    dataset_id: int,
    require_tested: bool = False,
    require_valid: bool = False,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        clauses = ["mr.dataset_id = ?"]
        if require_tested:
            clauses.append("mr.mae IS NOT NULL")
        if require_valid:
            clauses.append("mr.is_outdated = 0")
        where_sql = " AND ".join(clauses)
        row = conn.execute(
            f"""
            SELECT mr.*, d.dataset_name
            FROM model_runs mr
            JOIN datasets d ON d.id = mr.dataset_id
            WHERE {where_sql}
            ORDER BY mr.id DESC LIMIT 1
            """,
            (dataset_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_model_runs(dataset_id: Optional[int] = None, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        if dataset_id is not None:
            rows = conn.execute(
                """
                SELECT mr.*, d.dataset_name
                FROM model_runs mr
                JOIN datasets d ON d.id = mr.dataset_id
                WHERE mr.dataset_id = ?
                ORDER BY mr.id DESC
                """,
                (dataset_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT mr.*, d.dataset_name
                FROM model_runs mr
                JOIN datasets d ON d.id = mr.dataset_id
                ORDER BY mr.id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_split_predictions_df(
    model_run_id: int,
    split_set: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        if split_set:
            df = pd.read_sql_query(
                """
                SELECT * FROM testing_predictions
                WHERE model_run_id = ? AND split_set = ?
                ORDER BY target_month ASC
                """,
                conn,
                params=[model_run_id, split_set],
            )
        else:
            df = pd.read_sql_query(
                """
                SELECT * FROM testing_predictions
                WHERE model_run_id = ?
                ORDER BY target_month ASC
                """,
                conn,
                params=[model_run_id],
            )
    finally:
        conn.close()

    if not df.empty:
        df["feature_month_label"] = df["feature_month"].apply(format_month_id)
        df["target_month_label"] = df["target_month"].apply(format_month_id)
    return df


def get_feature_importances(model_run_id: int, db_path: Optional[Path] = None) -> pd.DataFrame:
    run_info = get_model_run_by_id(model_run_id, db_path=db_path)
    if not run_info:
        return pd.DataFrame()
    eval_path = resolve_model_path(run_info.get("eval_model_path"))
    if not eval_path.exists():
        return pd.DataFrame()
    rf_eval: RandomForestRegressor = joblib.load(eval_path)
    labels = [
        "Harga Bawang Putih (t)",
        "Curah Hujan (t)",
        "Jumlah Hari Hujan (t)",
        "Inflasi (t)",
        "Nomor Bulan Target (t+1)",
    ]
    return pd.DataFrame({"Variabel": labels, "Kepentingan": rf_eval.feature_importances_}).sort_values(
        "Kepentingan", ascending=False
    )
