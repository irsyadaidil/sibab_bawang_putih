import io
from datetime import datetime
from typing import Any, Dict, List, Optional

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from config import INDONESIAN_MONTHS


HEADER_FILL = PatternFill(start_color="1B4332", end_color="1B4332", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)
SUBHEADER_FILL = PatternFill(start_color="D8F3DC", end_color="D8F3DC", fill_type="solid")
THIN_BORDER = Border(
    left=Side(style="thin", color="CBD5E1"),
    right=Side(style="thin", color="CBD5E1"),
    top=Side(style="thin", color="CBD5E1"),
    bottom=Side(style="thin", color="CBD5E1"),
)


def _style_sheet(ws, headers: List[str], rows: List[List[Any]], number_formats: Optional[Dict[int, str]] = None) -> None:
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER

    for r_idx, row in enumerate(rows, start=2):
        ws.append(row)
        for c_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.border = THIN_BORDER
            if number_formats and c_idx in number_formats and isinstance(cell.value, (int, float)):
                cell.number_format = number_formats[c_idx]

    for col_idx in range(1, len(headers) + 1):
        col_letter = get_column_letter(col_idx)
        max_len = max(
            [len(str(ws.cell(row=r, column=col_idx).value or "")) for r in range(1, ws.max_row + 1)] or [10]
        )
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 14), 48)
    ws.freeze_panes = "A2"


def _wb_to_bytes(wb: openpyxl.Workbook) -> bytes:
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()


def generate_dataset_template_excel() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Dataset Asli"
    headers = [
        "Month",
        "Rainfall (mm)",
        "Garlic Price (Rp)",
        "Red Chili Price (Rp)",
        "Shallot Price (Rp)",
        "Garlic Price  (Rp)",
        "Number of Rainy Days",
        "Inflation",
    ]
    sample_rows = [
        [datetime(2024, 1, 1), 237.55, 36000, 45000, 34000, 35000, 16, 0.85],
        [datetime(2024, 2, 1), 162.31, 37000, 42000, 33500, 36500, 13, 0.99],
    ]
    _style_sheet(ws, headers, sample_rows, number_formats={1: "yyyy-mm-dd", 2: "#,##0.00", 3: "#,##0", 4: "#,##0", 5: "#,##0", 6: "#,##0", 7: "#,##0", 8: "0.00"})
    ws2 = wb.create_sheet("Petunjuk")
    _style_sheet(
        ws2,
        ["Kolom", "Keterangan"],
        [
            ["Month", "Tanggal awal bulan (format YYYY-MM-DD, misal 2024-01-01)."],
            ["Rainfall (mm)", "Curah hujan bulanan (mm)."],
            ["Garlic Price (Rp) [Kolom C]", "Kolom harga bawang putih sumber awal (opsional/pembanding)."],
            ["Red Chili Price (Rp)", "Harga cabai merah (opsional, tidak dipakai model utama)."],
            ["Shallot Price (Rp)", "Harga bawang merah (opsional, tidak dipakai model utama)."],
            ["Garlic Price  (Rp) [Kolom F]", "Kolom harga bawang putih utama yang digunakan sebagai X1 dan Y (sesuai workbook)."],
            ["Number of Rainy Days", "Jumlah hari hujan dalam sebulan."],
            ["Inflation", "Nilai inflasi bulanan/YTD (%)."],
        ],
    )
    return _wb_to_bytes(wb)


def export_dataset_excel(raw_df: pd.DataFrame) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Dataset Asli"
    headers = [
        "Month",
        "Rainfall (mm)",
        "Garlic Price (Rp)",
        "Red Chili Price (Rp)",
        "Shallot Price (Rp)",
        "Garlic Price  (Rp)",
        "Number of Rainy Days",
        "Inflation",
    ]
    rows = []
    for _, r in raw_df.iterrows():
        rows.append(
            [
                pd.to_datetime(r["month"]).to_pydatetime(),
                float(r["rainfall"]),
                float(r["garlic_price_source"]) if pd.notna(r["garlic_price_source"]) else None,
                float(r["red_chili_price"]) if pd.notna(r["red_chili_price"]) else None,
                float(r["shallot_price"]) if pd.notna(r["shallot_price"]) else None,
                float(r["garlic_price_used"]),
                float(r["rainy_days"]),
                float(r["inflation"]),
            ]
        )
    _style_sheet(ws, headers, rows, number_formats={1: "yyyy-mm-dd", 2: "#,##0.00", 3: "#,##0", 4: "#,##0", 5: "#,##0", 6: "#,##0", 7: "#,##0.##", 8: "0.00"})
    return _wb_to_bytes(wb)


def export_preprocessing_excel(prep_df: pd.DataFrame) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Preprocessing"
    headers = [
        "Feature Month",
        "Target Month",
        "Garlic Price (t)",
        "Rainfall (mm, t)",
        "Number of Rainy Days (t)",
        "Inflation (t)",
        "Target Month Number",
        "Actual Garlic Price (t+1)",
    ]
    rows = [
        [
            pd.to_datetime(r["feature_month"]).to_pydatetime(),
            pd.to_datetime(r["target_month"]).to_pydatetime(),
            float(r["x1"]),
            float(r["x2"]),
            float(r["x3"]),
            float(r["x4"]),
            int(r["x5"]),
            float(r["y"]),
        ]
        for _, r in prep_df.iterrows()
    ]
    _style_sheet(ws, headers, rows, number_formats={1: "yyyy-mm-dd", 2: "yyyy-mm-dd", 3: "#,##0.00", 4: "#,##0.00", 5: "#,##0.##", 6: "0.00", 7: "0", 8: "#,##0.00"})
    return _wb_to_bytes(wb)


def export_training_testing_excel(split_df: pd.DataFrame, model_run: Dict[str, Any]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Training Testing"
    headers = [
        "Feature Month",
        "Target Month",
        "Garlic Price (t)",
        "Rainfall (mm, t)",
        "Number of Rainy Days (t)",
        "Inflation (t)",
        "Target Month Number",
        "Actual Garlic Price (t+1)",
        "Set",
        "RF Prediction",
        "Naive Prediction",
        "RF Absolute Error",
        "Naive Absolute Error",
    ]
    rows = []
    for _, r in split_df.iterrows():
        rows.append(
            [
                pd.to_datetime(r["feature_month"]).to_pydatetime(),
                pd.to_datetime(r["target_month"]).to_pydatetime(),
                float(r["x1"]),
                float(r["x2"]),
                float(r["x3"]),
                float(r["x4"]),
                int(r["x5"]),
                float(r["actual_price"]),
                r["split_set"],
                float(r["rf_prediction"]) if pd.notna(r["rf_prediction"]) else None,
                float(r["naive_prediction"]) if pd.notna(r["naive_prediction"]) else None,
                float(r["rf_abs_error"]) if pd.notna(r["rf_abs_error"]) else None,
                float(r["naive_abs_error"]) if pd.notna(r["naive_abs_error"]) else None,
            ]
        )
    _style_sheet(
        ws,
        headers,
        rows,
        number_formats={1: "yyyy-mm-dd", 2: "yyyy-mm-dd", 3: "#,##0.00", 4: "#,##0.00", 5: "#,##0.##", 6: "0.00", 7: "0", 8: "#,##0.00", 10: "#,##0.00", 11: "#,##0.00", 12: "#,##0.00", 13: "#,##0.00"},
    )
    ws_info = wb.create_sheet("Parameter Model")
    _style_sheet(
        ws_info,
        ["Parameter", "Nilai"],
        [
            ["Dataset", model_run.get("dataset_name", "-")],
            ["Model", model_run.get("model_name", "-")],
            ["n_estimators", model_run.get("n_estimators")],
            ["max_depth", model_run.get("max_depth")],
            ["min_samples_split", model_run.get("min_samples_split")],
            ["min_samples_leaf", model_run.get("min_samples_leaf")],
            ["random_state", model_run.get("random_state")],
            ["Jumlah Training", model_run.get("train_size")],
            ["Jumlah Testing", model_run.get("test_size")],
        ],
    )
    return _wb_to_bytes(wb)


def export_evaluation_excel(model_run: Dict[str, Any], interpretation_text: str) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Evaluasi"
    headers = ["Model", "Metrik", "Nilai"]
    rows = [
        ["Random Forest", "MAE", model_run.get("mae")],
        ["Random Forest", "RMSE", model_run.get("rmse")],
        ["Random Forest", "R²", model_run.get("r2")],
        ["Baseline Naive", "MAE", model_run.get("baseline_mae")],
        ["Baseline Naive", "RMSE", model_run.get("baseline_rmse")],
        ["Baseline Naive", "R²", model_run.get("baseline_r2")],
    ]
    _style_sheet(ws, headers, rows, number_formats={3: "#,##0.000000"})
    ws2 = wb.create_sheet("Interpretasi")
    _style_sheet(ws2, ["Ringkasan", "Keterangan"], [["Interpretasi Otomatis", interpretation_text]])
    return _wb_to_bytes(wb)


def export_prediction_excel(pred_df: pd.DataFrame, title: str = "Prediksi") -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = title[:31]
    headers = [
        "Bulan Target",
        "Bulan Fitur",
        "Harga Bawang Putih Input (t)",
        "Rainfall Input (t)",
        "Hari Hujan Input (t)",
        "Inflation Input (t)",
        "Nomor Bulan Target",
        "Prediksi RF (Rp)",
        "Sumber Input",
    ]
    rows = []
    for _, r in pred_df.iterrows():
        pm = r.get("prediction_month")
        fm = r.get("feature_month")
        rows.append(
            [
                pd.to_datetime(pm).to_pydatetime() if pm else "-",
                pd.to_datetime(fm).to_pydatetime() if fm and str(fm) != "-" else "-",
                float(r["input_price"]),
                float(r["rainfall"]),
                float(r["rainy_days"]),
                float(r["inflation"]),
                int(r["target_month_number"]),
                float(r["predicted_price"]),
                str(r["input_source"]),
            ]
        )
    _style_sheet(ws, headers, rows, number_formats={1: "yyyy-mm-dd", 2: "yyyy-mm-dd", 3: "#,##0.00", 4: "#,##0.00", 5: "#,##0.##", 6: "0.0000", 7: "0", 8: "#,##0.00"})
    return _wb_to_bytes(wb)


def export_full_research_report(
    dataset_info: Dict[str, Any],
    raw_df: pd.DataFrame,
    prep_df: pd.DataFrame,
    split_df: pd.DataFrame,
    model_run: Dict[str, Any],
    assumptions_df: Optional[pd.DataFrame],
    pred_df: Optional[pd.DataFrame],
    interpretation_text: str,
) -> bytes:
    wb = openpyxl.Workbook()

    # 1. Panduan / Ringkasan
    ws_guide = wb.active
    ws_guide.title = "Panduan"
    guide_rows = [
        ["Sistem", "SIPAB — Sistem Informasi Prediksi Harga Bawang Putih"],
        ["Dataset Aktif", dataset_info.get("dataset_name", "-")],
        ["Periode Dataset", f"{dataset_info.get('start_period', '-')} s/d {dataset_info.get('end_period', '-')}"],
        ["Total Data Asli", len(raw_df)],
        ["Total Pasangan Preprocessing", len(prep_df)],
        ["Training / Testing", f"{model_run.get('train_size', '-')} / {model_run.get('test_size', '-')}"],
        ["Model", f"RandomForestRegressor(n_estimators={model_run.get('n_estimators')}, max_depth={model_run.get('max_depth')}, min_samples_split={model_run.get('min_samples_split')}, min_samples_leaf={model_run.get('min_samples_leaf')}, random_state={model_run.get('random_state')})"],
        ["Evaluasi Random Forest", f"MAE={model_run.get('mae'):,.2f}; RMSE={model_run.get('rmse'):,.2f}; R²={model_run.get('r2'):.4f}" if model_run.get("mae") is not None else "-"],
        ["Evaluasi Baseline Naive", f"MAE={model_run.get('baseline_mae'):,.2f}; RMSE={model_run.get('baseline_rmse'):,.2f}; R²={model_run.get('baseline_r2'):.4f}" if model_run.get("baseline_mae") is not None else "-"],
        ["Interpretasi", interpretation_text],
        ["Waktu Ekspor", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
    ]
    _style_sheet(ws_guide, ["Bagian", "Keterangan"], guide_rows)

    # 2. Dataset Asli
    ws_raw = wb.create_sheet("Dataset Asli")
    raw_headers = ["Month", "Rainfall (mm)", "Garlic Price (Rp)", "Red Chili Price (Rp)", "Shallot Price (Rp)", "Garlic Price  (Rp)", "Number of Rainy Days", "Inflation"]
    raw_rows = [
        [
            pd.to_datetime(r["month"]).to_pydatetime(),
            float(r["rainfall"]),
            float(r["garlic_price_source"]) if pd.notna(r["garlic_price_source"]) else None,
            float(r["red_chili_price"]) if pd.notna(r["red_chili_price"]) else None,
            float(r["shallot_price"]) if pd.notna(r["shallot_price"]) else None,
            float(r["garlic_price_used"]),
            float(r["rainy_days"]),
            float(r["inflation"]),
        ]
        for _, r in raw_df.iterrows()
    ]
    _style_sheet(ws_raw, raw_headers, raw_rows, number_formats={1: "yyyy-mm-dd", 2: "#,##0.00", 3: "#,##0", 4: "#,##0", 5: "#,##0", 6: "#,##0", 7: "#,##0.##", 8: "0.00"})

    # 3. Seleksi Variabel
    ws_sel = wb.create_sheet("Seleksi Variabel")
    _style_sheet(
        ws_sel,
        ["Peran", "Variabel", "Keterangan", "Keputusan"],
        [
            ["Y", "Garlic Price (Rp) bulan t+1", "Harga bawang putih yang diprediksi", "Digunakan"],
            ["X1", "Garlic Price (Rp) bulan t", "Harga bawang putih bulan input", "Digunakan"],
            ["X2", "Rainfall (mm) bulan t", "Curah hujan bulan input", "Digunakan"],
            ["X3", "Number of Rainy Days bulan t", "Jumlah hari hujan bulan input", "Digunakan"],
            ["X4", "Inflation bulan t", "Inflasi bulan input", "Digunakan"],
            ["X5", "Nomor bulan target", "Nomor bulan t+1 (1–12)", "Digunakan"],
            ["—", "Cayenne Price (Rp)", "Harga cabai rawit", "Tidak digunakan"],
            ["—", "Red Chili Price (Rp)", "Harga cabai merah", "Tidak digunakan"],
            ["—", "Shallot Price (Rp)", "Harga bawang merah", "Tidak digunakan"],
        ],
    )

    # 4. Preprocessing
    ws_prep = wb.create_sheet("Preprocessing")
    prep_headers = ["Feature Month", "Target Month", "Garlic Price (t)", "Rainfall (mm, t)", "Number of Rainy Days (t)", "Inflation (t)", "Target Month Number", "Actual Garlic Price (t+1)"]
    prep_rows = [
        [
            pd.to_datetime(r["feature_month"]).to_pydatetime(),
            pd.to_datetime(r["target_month"]).to_pydatetime(),
            float(r["x1"]),
            float(r["x2"]),
            float(r["x3"]),
            float(r["x4"]),
            int(r["x5"]),
            float(r["y"]),
        ]
        for _, r in prep_df.iterrows()
    ]
    _style_sheet(ws_prep, prep_headers, prep_rows, number_formats={1: "yyyy-mm-dd", 2: "yyyy-mm-dd", 3: "#,##0.00", 4: "#,##0.00", 5: "#,##0.##", 6: "0.00", 7: "0", 8: "#,##0.00"})

    # 5. Training Testing
    ws_tt = wb.create_sheet("Training Testing")
    tt_headers = ["Feature Month", "Target Month", "Garlic Price (t)", "Rainfall (mm, t)", "Number of Rainy Days (t)", "Inflation (t)", "Target Month Number", "Actual Garlic Price (t+1)", "Set", "RF Prediction", "Naive Prediction", "RF Absolute Error", "Naive Absolute Error"]
    tt_rows = [
        [
            pd.to_datetime(r["feature_month"]).to_pydatetime(),
            pd.to_datetime(r["target_month"]).to_pydatetime(),
            float(r["x1"]),
            float(r["x2"]),
            float(r["x3"]),
            float(r["x4"]),
            int(r["x5"]),
            float(r["actual_price"]),
            r["split_set"],
            float(r["rf_prediction"]) if pd.notna(r["rf_prediction"]) else None,
            float(r["naive_prediction"]) if pd.notna(r["naive_prediction"]) else None,
            float(r["rf_abs_error"]) if pd.notna(r["rf_abs_error"]) else None,
            float(r["naive_abs_error"]) if pd.notna(r["naive_abs_error"]) else None,
        ]
        for _, r in split_df.iterrows()
    ]
    _style_sheet(ws_tt, tt_headers, tt_rows, number_formats={1: "yyyy-mm-dd", 2: "yyyy-mm-dd", 3: "#,##0.00", 8: "#,##0.00", 10: "#,##0.00", 11: "#,##0.00", 12: "#,##0.00", 13: "#,##0.00"})

    # 6. Evaluasi
    ws_ev = wb.create_sheet("Evaluasi")
    _style_sheet(
        ws_ev,
        ["Model", "Metrik", "Nilai"],
        [
            ["Random Forest", "MAE", model_run.get("mae")],
            ["Random Forest", "RMSE", model_run.get("rmse")],
            ["Random Forest", "R²", model_run.get("r2")],
            ["Baseline Naive", "MAE", model_run.get("baseline_mae")],
            ["Baseline Naive", "RMSE", model_run.get("baseline_rmse")],
            ["Baseline Naive", "R²", model_run.get("baseline_r2")],
        ],
        number_formats={3: "#,##0.000000"},
    )

    # 7. Asumsi
    if assumptions_df is not None and not assumptions_df.empty:
        ws_as = wb.create_sheet("Asumsi Historis")
        as_rows = [
            [
                int(r["month_num"]),
                INDONESIAN_MONTHS[int(r["month_num"])],
                float(r["rainfall"]),
                float(r["rainy_days"]),
                float(r["inflation"]),
                "Rata-rata historis dataset aktif; asumsi, bukan data aktual.",
            ]
            for _, r in assumptions_df.iterrows()
        ]
        _style_sheet(ws_as, ["Nomor Bulan", "Nama Bulan", "Asumsi Rainfall (mm)", "Asumsi Hari Hujan", "Asumsi Inflation", "Keterangan"], as_rows)

    # 8. Prediksi
    if pred_df is not None and not pred_df.empty:
        ws_pr = wb.create_sheet("Prediksi")
        pr_rows = [
            [
                pd.to_datetime(r["prediction_month"]).to_pydatetime(),
                pd.to_datetime(r["feature_month"]).to_pydatetime() if r.get("feature_month") else "-",
                float(r["input_price"]),
                float(r["rainfall"]),
                float(r["rainy_days"]),
                float(r["inflation"]),
                int(r["target_month_number"]),
                float(r["predicted_price"]),
                str(r["input_source"]),
            ]
            for _, r in pred_df.iterrows()
        ]
        _style_sheet(
            ws_pr,
            ["Bulan Target", "Bulan Fitur", "Harga Bawang Putih Input (t)", "Rainfall Input (t)", "Hari Hujan Input (t)", "Inflation Input (t)", "Nomor Bulan Target", "Prediksi RF (Rp)", "Sumber Input"],
            pr_rows,
            number_formats={1: "yyyy-mm-dd", 2: "yyyy-mm-dd", 3: "#,##0.00", 8: "#,##0.00"},
        )

    return _wb_to_bytes(wb)
