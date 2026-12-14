from typing import Any, Dict, List
import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from config import BENCHMARK_TOLERANCE, WORKBOOK_EVAL_BENCHMARK


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_t, y_p)),
        "rmse": float(root_mean_squared_error(y_t, y_p)),
        "r2": float(r2_score(y_t, y_p)),
    }


def compare_with_workbook_benchmark(
    rf_metrics: Dict[str, float],
    naive_metrics: Dict[str, float],
    tolerance: float = BENCHMARK_TOLERANCE,
) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    all_matched = True

    for model_label, actual_metrics in [("Random Forest", rf_metrics), ("Baseline Naive", naive_metrics)]:
        ref = WORKBOOK_EVAL_BENCHMARK[model_label]
        for metric_key in ("mae", "rmse", "r2"):
            actual_val = actual_metrics[metric_key]
            ref_val = ref[metric_key]
            diff = abs(actual_val - ref_val)
            matched = diff <= tolerance
            if not matched:
                all_matched = False
            checks.append(
                {
                    "model": model_label,
                    "metric": metric_key.upper() if metric_key != "r2" else "R²",
                    "system_value": actual_val,
                    "workbook_value": ref_val,
                    "abs_diff": diff,
                    "matched": matched,
                }
            )

    diagnostics: List[str] = []
    if not all_matched:
        diagnostics = [
            "Periksa apakah dataset aktif adalah dataset awal 2016–2023 (96 baris asli / 95 pasangan preprocessing).",
            "Pastikan kolom harga bawang putih yang digunakan adalah kolom F (bukan kolom C).",
            "Pastikan pembagian kronologis menggunakan 71 data training (target Feb 2016–Des 2021) dan 24 data testing (target Jan 2022–Des 2023).",
            "Pastikan parameter Random Forest sesuai konfigurasi penelitian (n_estimators=100, max_depth=5, min_samples_split=2, min_samples_leaf=2, random_state=42).",
        ]

    return {
        "all_matched": all_matched,
        "tolerance": tolerance,
        "checks": checks,
        "diagnostics": diagnostics,
    }


def generate_evaluation_interpretation(
    rf_metrics: Dict[str, float],
    naive_metrics: Dict[str, float],
) -> Dict[str, Any]:
    rf_mae, rf_rmse, rf_r2 = rf_metrics["mae"], rf_metrics["rmse"], rf_metrics["r2"]
    nv_mae, nv_rmse, nv_r2 = naive_metrics["mae"], naive_metrics["rmse"], naive_metrics["r2"]

    rf_better_mae = rf_mae < nv_mae
    rf_better_rmse = rf_rmse < nv_rmse
    rf_better_r2 = rf_r2 > nv_r2

    summary_head = (
        f"Pada pengujian ini, Random Forest memperoleh nilai MAE sebesar {rf_mae:,.2f}, "
        f"RMSE sebesar {rf_rmse:,.2f}, dan R² sebesar {rf_r2:.4f}. "
        f"Sementara itu, Baseline Naive memperoleh MAE sebesar {nv_mae:,.2f}, "
        f"RMSE sebesar {nv_rmse:,.2f}, dan R² sebesar {nv_r2:.4f}."
    )

    if rf_better_mae and rf_better_rmse and rf_better_r2:
        verdict = "rf_better"
        conclusion = (
            "Berdasarkan hasil tersebut, Random Forest Regression menunjukkan performa yang lebih baik "
            "dibandingkan Baseline Naive pada ketiga metrik evaluasi (MAE dan RMSE lebih kecil, serta R² lebih besar)."
        )
    elif not rf_better_mae and not rf_better_rmse and not rf_better_r2:
        verdict = "naive_better"
        conclusion = (
            "Berdasarkan hasil tersebut, Baseline Naive masih menunjukkan performa yang lebih baik "
            "dibandingkan Random Forest pada konfigurasi pengujian ini (MAE dan RMSE lebih rendah, serta R² lebih tinggi)."
        )
    else:
        verdict = "mixed"
        better_parts = []
        if rf_better_mae:
            better_parts.append("MAE")
        if rf_better_rmse:
            better_parts.append("RMSE")
        if rf_better_r2:
            better_parts.append("R²")
        conclusion = (
            f"Hasil menunjukkan performa campuran: Random Forest unggul pada metrik {', '.join(better_parts)}, "
            f"sedangkan Baseline Naive lebih unggul pada metrik lainnya."
        )

    return {
        "verdict": verdict,
        "text": f"{summary_head} {conclusion}",
        "rf_better_mae": rf_better_mae,
        "rf_better_rmse": rf_better_rmse,
        "rf_better_r2": rf_better_r2,
    }
