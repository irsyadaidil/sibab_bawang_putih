import sqlite3
from pathlib import Path
from typing import Optional
from config import DATABASE_DIR, DATABASE_PATH, MODEL_STORAGE_DIR, EXPORTS_DIR


def ensure_directories() -> None:
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    ensure_directories()
    target_path = Path(db_path) if db_path is not None else DATABASE_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_name TEXT NOT NULL,
                upload_date TEXT NOT NULL,
                start_period TEXT,
                end_period TEXT,
                total_rows INTEGER NOT NULL DEFAULT 0,
                is_active INTEGER NOT NULL DEFAULT 0,
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS garlic_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                month TEXT NOT NULL,
                rainfall REAL NOT NULL,
                garlic_price_source REAL,
                garlic_price_used REAL NOT NULL,
                red_chili_price REAL,
                shallot_price REAL,
                rainy_days REAL NOT NULL,
                inflation REAL NOT NULL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE,
                UNIQUE(dataset_id, month)
            );

            CREATE TABLE IF NOT EXISTS preprocessing_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                feature_month TEXT NOT NULL,
                target_month TEXT NOT NULL,
                x1 REAL NOT NULL,
                x2 REAL NOT NULL,
                x3 REAL NOT NULL,
                x4 REAL NOT NULL,
                x5 INTEGER NOT NULL,
                y REAL NOT NULL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS model_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                is_research_default INTEGER NOT NULL DEFAULT 1,
                n_estimators INTEGER NOT NULL,
                max_depth INTEGER,
                min_samples_split INTEGER NOT NULL,
                min_samples_leaf INTEGER NOT NULL,
                random_state INTEGER NOT NULL,
                train_size INTEGER NOT NULL,
                test_size INTEGER NOT NULL,
                mae REAL,
                rmse REAL,
                r2 REAL,
                baseline_mae REAL,
                baseline_rmse REAL,
                baseline_r2 REAL,
                eval_model_path TEXT,
                full_model_path TEXT,
                is_outdated INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS testing_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_run_id INTEGER NOT NULL,
                feature_month TEXT NOT NULL,
                target_month TEXT NOT NULL,
                split_set TEXT NOT NULL,
                x1 REAL NOT NULL,
                x2 REAL NOT NULL,
                x3 REAL NOT NULL,
                x4 REAL NOT NULL,
                x5 INTEGER NOT NULL,
                actual_price REAL NOT NULL,
                rf_prediction REAL,
                naive_prediction REAL,
                rf_abs_error REAL,
                naive_abs_error REAL,
                FOREIGN KEY (model_run_id) REFERENCES model_runs(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS prediction_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_run_id INTEGER NOT NULL,
                batch_id TEXT NOT NULL,
                prediction_type TEXT NOT NULL,
                assumption_method TEXT NOT NULL,
                feature_month TEXT,
                prediction_month TEXT NOT NULL,
                target_month_number INTEGER NOT NULL,
                predicted_price REAL NOT NULL,
                input_price REAL NOT NULL,
                rainfall REAL NOT NULL,
                rainy_days REAL NOT NULL,
                inflation REAL NOT NULL,
                input_source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (model_run_id) REFERENCES model_runs(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS model_configs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                config_name TEXT NOT NULL,
                is_research_default INTEGER NOT NULL DEFAULT 0,
                is_selected INTEGER NOT NULL DEFAULT 0,
                n_estimators INTEGER NOT NULL,
                max_depth INTEGER,
                min_samples_split INTEGER NOT NULL,
                min_samples_leaf INTEGER NOT NULL,
                random_state INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

        # Ensure default research configuration exists
        existing_default = cur.execute(
            "SELECT id FROM model_configs WHERE is_research_default = 1"
        ).fetchone()
        if existing_default is None:
            from datetime import datetime
            cur.execute(
                """
                INSERT INTO model_configs (
                    config_name, is_research_default, is_selected,
                    n_estimators, max_depth, min_samples_split, min_samples_leaf, random_state, created_at
                ) VALUES (?, 1, 1, 100, 5, 2, 2, 42, ?)
                """,
                ("Konfigurasi Penelitian Utama (Workbook)", datetime.now().isoformat(timespec="seconds")),
            )
        conn.commit()
    finally:
        conn.close()
