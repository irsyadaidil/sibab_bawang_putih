import os
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

# Pastikan folder SIPAB berada di sys.path
SIPAB_DIR = Path(__file__).resolve().parent.parent
if str(SIPAB_DIR) not in sys.path:
    sys.path.insert(0, str(SIPAB_DIR))

from config import BENCHMARK_TOLERANCE, WORKBOOK_2024_BENCHMARK, WORKBOOK_EVAL_BENCHMARK
from database import init_db
from services.data_service import (
    add_single_row,
    create_dataset_with_rows,
    delete_rows,
    get_active_dataset,
    get_dataset_rows,
    inspect_uploaded_file,
    update_single_row,
    validate_and_normalize_dataframe,
)
from services.evaluation_service import compare_with_workbook_benchmark, generate_evaluation_interpretation
from services.prediction_service import (
    compare_2024_with_workbook,
    predict_recursive_12_months,
    predict_single_month,
)
from services.preprocessing_service import get_preprocessing_results, run_preprocessing
from services.random_forest_service import (
    get_latest_model_run,
    get_split_predictions_df,
    run_training_and_testing,
)


WORKBOOK_CANDIDATES = [
    Path(r"C:\Users\tlogo\Downloads\Workbook_RF_Bawang_Putih_Revisi(1).xlsx"),
    Path(r"C:\Users\tlogo\Downloads\Workbook_RF_Bawang_Putih_Revisi.xlsx"),
    SIPAB_DIR.parent / "Workbook_RF_Bawang_Putih_Revisi(1).xlsx",
    SIPAB_DIR.parent / "Workbook_RF_Bawang_Putih_Revisi.xlsx",
]


def find_workbook_path() -> Path:
    for p in WORKBOOK_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("Workbook penelitian tidak ditemukan di lokasi kandidat pengujian.")


class TestSIPABSystem(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.db_path = self.tmp_path / "test_sipab.db"
        self.model_dir = self.tmp_path / "models"
        init_db(db_path=self.db_path)
        self.wb_path = find_workbook_path()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _import_workbook_dataset(self) -> int:
        file_bytes = self.wb_path.read_bytes()
        inspection = inspect_uploaded_file(file_bytes, self.wb_path.name)
        self.assertTrue(inspection.is_garlic_ambiguous, "Harus mendeteksi ambiguitas kolom C dan F pada workbook.")
        self.assertEqual(inspection.suggested_mapping["garlic_price_used"], 5, "Default harus memilih Kolom F (indeks 5).")
        self.assertEqual(inspection.suggested_mapping["garlic_price_source"], 2, "Kolom C (indeks 2) sebagai pembanding.")

        val = validate_and_normalize_dataframe(inspection.raw_df, inspection.suggested_mapping)
        self.assertTrue(val.is_valid, f"Validasi gagal: {val.errors}")
        self.assertEqual(val.total_rows, 96)
        ds_id = create_dataset_with_rows("Dataset Workbook 2016-2023", val.clean_df, activate=True, db_path=self.db_path)
        return ds_id

    def test_1_to_5_full_workbook_reproduction(self) -> None:
        # Pengujian 1 — Import Dataset
        ds_id = self._import_workbook_dataset()
        active_ds = get_active_dataset(db_path=self.db_path)
        self.assertIsNotNone(active_ds)
        self.assertEqual(active_ds["total_rows"], 96)

        # Pengujian 2 — Preprocessing (96 -> 95)
        prep_res = run_preprocessing(ds_id, db_path=self.db_path)
        self.assertEqual(prep_res["raw_count"], 96)
        self.assertEqual(prep_res["preprocessed_count"], 95)
        prep_df = get_preprocessing_results(ds_id, db_path=self.db_path)
        self.assertEqual(len(prep_df), 95)

        # Pengujian 3 — Training dan Testing (71 Training, 24 Testing)
        run_info = run_training_and_testing(ds_id, model_dir=self.model_dir, db_path=self.db_path)
        self.assertEqual(run_info["train_size"], 71)
        self.assertEqual(run_info["test_size"], 24)

        train_df = get_split_predictions_df(int(run_info["id"]), split_set="Training", db_path=self.db_path)
        test_df = get_split_predictions_df(int(run_info["id"]), split_set="Testing", db_path=self.db_path)
        self.assertEqual(len(train_df), 71)
        self.assertEqual(len(test_df), 24)
        self.assertEqual(train_df.iloc[0]["target_month"], "2016-02-01")
        self.assertEqual(train_df.iloc[-1]["target_month"], "2021-12-01")
        self.assertEqual(test_df.iloc[0]["target_month"], "2022-01-01")
        self.assertEqual(test_df.iloc[-1]["target_month"], "2023-12-01")

        # Pengujian 4 — Evaluasi (Toleransi <= 0.01)
        rf_metrics = {"mae": run_info["mae"], "rmse": run_info["rmse"], "r2": run_info["r2"]}
        nv_metrics = {"mae": run_info["baseline_mae"], "rmse": run_info["baseline_rmse"], "r2": run_info["baseline_r2"]}
        bench = compare_with_workbook_benchmark(rf_metrics, nv_metrics, tolerance=BENCHMARK_TOLERANCE)
        self.assertTrue(bench["all_matched"], f"Evaluasi tidak sesuai workbook: {bench['checks']}")

        interp = generate_evaluation_interpretation(rf_metrics, nv_metrics)
        self.assertEqual(interp["verdict"], "naive_better")

        # Pengujian 5 — Prediksi 2024 (12 bulan berantai)
        pred_12 = predict_recursive_12_months(
            ds_id,
            assumption_method="Rata-rata historis",
            model_dir=self.model_dir,
            db_path=self.db_path,
        )
        res_12_df = pred_12["results_df"]
        self.assertEqual(len(res_12_df), 12)
        cmp24 = compare_2024_with_workbook(res_12_df, tolerance=BENCHMARK_TOLERANCE)
        self.assertTrue(cmp24["all_matched"], f"Prediksi 2024 tidak sesuai workbook:\n{cmp24['comparison_df']}")

        # Uji prediksi 1 bulan juga berjalan & tersimpan
        single_res = predict_single_month(
            dataset_id=ds_id,
            input_price=34375.0,
            rainfall=322.0,
            rainy_days=24.0,
            inflation=1.74,
            target_month_str="2024-01-01",
            model_dir=self.model_dir,
            db_path=self.db_path,
        )
        self.assertAlmostEqual(single_res["predicted_price"], WORKBOOK_2024_BENCHMARK[1], delta=BENCHMARK_TOLERANCE)

    def test_6_crud_operations_and_invalidation(self) -> None:
        ds_id = self._import_workbook_dataset()
        run_preprocessing(ds_id, db_path=self.db_path)
        run_training_and_testing(ds_id, model_dir=self.model_dir, db_path=self.db_path)

        # Create
        new_row_id = add_single_row(
            ds_id,
            {
                "month": "2024-01-01",
                "rainfall": 240.0,
                "garlic_price_used": 38000.0,
                "rainy_days": 16.0,
                "inflation": 0.80,
            },
            db_path=self.db_path,
        )
        rows = get_dataset_rows(ds_id, db_path=self.db_path)
        self.assertEqual(len(rows), 97)

        # Pastikan model lama ditandai usang dan preprocessing dibersihkan
        self.assertTrue(get_preprocessing_results(ds_id, db_path=self.db_path).empty)
        old_run = get_latest_model_run(ds_id, db_path=self.db_path)
        self.assertEqual(old_run["is_outdated"], 1)

        # Update
        update_single_row(
            new_row_id,
            {
                "month": "2024-01-01",
                "rainfall": 255.0,
                "garlic_price_used": 39500.0,
                "rainy_days": 17.0,
                "inflation": 0.90,
            },
            db_path=self.db_path,
        )
        rows_after_upd = get_dataset_rows(ds_id, db_path=self.db_path)
        updated_row = rows_after_upd[rows_after_upd["id"] == new_row_id].iloc[0]
        self.assertEqual(float(updated_row["garlic_price_used"]), 39500.0)

        # Delete
        deleted = delete_rows(ds_id, [new_row_id], db_path=self.db_path)
        self.assertEqual(deleted, 1)
        rows_after_del = get_dataset_rows(ds_id, db_path=self.db_path)
        self.assertEqual(len(rows_after_del), 96)

    def test_7_new_dataset_isolation_and_retraining(self) -> None:
        ds1_id = self._import_workbook_dataset()
        run_preprocessing(ds1_id, db_path=self.db_path)
        run1 = run_training_and_testing(ds1_id, model_dir=self.model_dir, db_path=self.db_path)

        # Buat dataset baru 2016-2024 (tambahkan 12 bulan baru dari dataset awal -> 108 baris)
        base_df = get_dataset_rows(ds1_id, db_path=self.db_path)[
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
        ]
        extra_rows = []
        for m in range(1, 13):
            extra_rows.append(
                {
                    "month": f"2024-{m:02d}-01",
                    "rainfall": 200.0 + m * 5,
                    "garlic_price_source": 40000.0,
                    "garlic_price_used": 39000.0 + m * 300,
                    "red_chili_price": 45000.0,
                    "shallot_price": 35000.0,
                    "rainy_days": 14.0,
                    "inflation": 1.2 + m * 0.05,
                }
            )
        new_df = pd.concat([base_df, pd.DataFrame(extra_rows)], ignore_index=True)
        ds2_id = create_dataset_with_rows("Dataset Baru 2016-2024", new_df, activate=True, db_path=self.db_path)

        prep2 = run_preprocessing(ds2_id, db_path=self.db_path)
        self.assertEqual(prep2["raw_count"], 108)
        self.assertEqual(prep2["preprocessed_count"], 107)

        run2 = run_training_and_testing(ds2_id, model_dir=self.model_dir, db_path=self.db_path)
        self.assertEqual(run2["dataset_id"], ds2_id)
        self.assertNotEqual(run2["id"], run1["id"])
        self.assertEqual(run2["train_size"], 83)  # 107 - 24
        self.assertEqual(run2["test_size"], 24)
        self.assertNotAlmostEqual(run2["mae"], run1["mae"], places=2)

        # Prediksi 12 bulan untuk dataset baru harus mulai dari Januari 2025
        pred_2025 = predict_recursive_12_months(ds2_id, model_dir=self.model_dir, db_path=self.db_path)
        self.assertEqual(pred_2025["results_df"].iloc[0]["prediction_month"], "2025-01-01")
        self.assertEqual(pred_2025["results_df"].iloc[-1]["prediction_month"], "2025-12-01")


if __name__ == "__main__":
    unittest.main(verbosity=2)
