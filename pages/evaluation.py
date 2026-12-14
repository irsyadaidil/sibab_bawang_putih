import pandas as pd
import plotly.express as px
import streamlit as st

from config import THEME_COLORS
from services.data_service import get_dataset_rows
from services.evaluation_service import compare_with_workbook_benchmark, generate_evaluation_interpretation
from services.export_service import export_evaluation_excel, export_full_research_report
from services.prediction_service import (
    compute_historical_monthly_assumptions,
    get_prediction_batch_details,
    list_prediction_batches,
)
from services.preprocessing_service import get_preprocessing_results
from services.random_forest_service import get_latest_model_run, get_split_predictions_df
from ui_helpers import render_kpi_card, render_page_header, require_active_dataset


def render() -> None:
    render_page_header(
        "Evaluasi Model",
        "Pengukuran performa Random Forest Regression dan Baseline Naive menggunakan MAE, RMSE, dan R²",
    )

    ds = require_active_dataset()
    if ds is None:
        return

    latest_run = get_latest_model_run(ds["id"], require_tested=True)
    if latest_run is None:
        st.info("Belum ada hasil pengujian model. Silakan buka menu **Training & Testing** dan jalankan Training serta Testing terlebih dahulu.")
        return

    if latest_run.get("is_outdated") == 1:
        st.warning("Dataset aktif telah berubah sejak pengujian terakhir. Jalankan ulang Training & Testing agar evaluasi terbaru tersedia.")

    rf_metrics = {
        "mae": float(latest_run["mae"]),
        "rmse": float(latest_run["rmse"]),
        "r2": float(latest_run["r2"]),
    }
    naive_metrics = {
        "mae": float(latest_run["baseline_mae"]),
        "rmse": float(latest_run["baseline_rmse"]),
        "r2": float(latest_run["baseline_r2"]),
    }

    st.subheader("Metrik Evaluasi pada Data Testing")
    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "Mean Absolute Error (MAE)",
            f"RF: {rf_metrics['mae']:,.4f}",
            f"Baseline Naive: {naive_metrics['mae']:,.4f}",
        )
    with c2:
        render_kpi_card(
            "Root Mean Squared Error (RMSE)",
            f"RF: {rf_metrics['rmse']:,.4f}",
            f"Baseline Naive: {naive_metrics['rmse']:,.4f}",
        )
    with c3:
        render_kpi_card(
            "R-squared (R²)",
            f"RF: {rf_metrics['r2']:.6f}",
            f"Baseline Naive: {naive_metrics['r2']:.6f}",
        )

    eval_table = pd.DataFrame(
        [
            {"Metrik": "MAE", "Random Forest": rf_metrics["mae"], "Baseline Naive": naive_metrics["mae"]},
            {"Metrik": "RMSE", "Random Forest": rf_metrics["rmse"], "Baseline Naive": naive_metrics["rmse"]},
            {"Metrik": "R²", "Random Forest": rf_metrics["r2"], "Baseline Naive": naive_metrics["r2"]},
        ]
    )
    st.dataframe(eval_table, use_container_width=True, hide_index=True)

    # Grafik perbandingan performa
    g1, g2 = st.columns(2)
    with g1:
        err_df = pd.DataFrame(
            {
                "Metrik": ["MAE", "MAE", "RMSE", "RMSE"],
                "Model": ["Random Forest", "Baseline Naive", "Random Forest", "Baseline Naive"],
                "Nilai": [rf_metrics["mae"], naive_metrics["mae"], rf_metrics["rmse"], naive_metrics["rmse"]],
            }
        )
        fig_err = px.bar(
            err_df,
            x="Metrik",
            y="Nilai",
            color="Model",
            barmode="group",
            text_auto=".2f",
            title="Perbandingan Error (MAE & RMSE — Lebih Kecil Lebih Baik)",
            color_discrete_map={"Random Forest": THEME_COLORS["primary"], "Baseline Naive": "#94A3B8"},
        )
        fig_err.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_err, use_container_width=True)

    with g2:
        r2_df = pd.DataFrame(
            {
                "Model": ["Random Forest", "Baseline Naive"],
                "R²": [rf_metrics["r2"], naive_metrics["r2"]],
            }
        )
        fig_r2 = px.bar(
            r2_df,
            x="Model",
            y="R²",
            color="Model",
            text_auto=".4f",
            title="Perbandingan R² (Lebih Besar Lebih Baik)",
            color_discrete_map={"Random Forest": THEME_COLORS["primary"], "Baseline Naive": "#94A3B8"},
        )
        fig_r2.update_layout(height=340, yaxis=dict(range=[0, 1.05]), margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        st.plotly_chart(fig_r2, use_container_width=True)

    # Interpretasi otomatis
    interp = generate_evaluation_interpretation(rf_metrics, naive_metrics)
    st.subheader("Interpretasi Otomatis")
    if interp["verdict"] == "rf_better":
        st.success(interp["text"])
    elif interp["verdict"] == "naive_better":
        st.info(interp["text"])
    else:
        st.info(interp["text"])

    # Perbandingan dengan nilai acuan workbook penelitian
    st.subheader("Verifikasi Kesesuaian dengan Workbook Penelitian")
    bench = compare_with_workbook_benchmark(rf_metrics, naive_metrics)
    bench_df = pd.DataFrame(bench["checks"]).rename(
        columns={
            "model": "Model",
            "metric": "Metrik",
            "system_value": "Hasil Sistem",
            "workbook_value": "Acuan Workbook",
            "abs_diff": "Selisih Absolut",
            "matched": "Sesuai (≤ 0.01)",
        }
    )
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

    if bench["all_matched"]:
        st.success("Seluruh metrik evaluasi sistem **SESUAI** dengan nilai acuan pada workbook penelitian (selisih ≤ 0.01).")
    else:
        st.warning(
            "Terdapat perbedaan antara hasil perhitungan sistem saat ini dengan nilai acuan workbook awal. "
            "Hal ini wajar apabila Anda menggunakan dataset baru/berbeda atau konfigurasi eksperimen. "
            "Kemungkinan penyebab perbedaan:"
        )
        for d in bench["diagnostics"]:
            st.markdown(f"- {d}")

    # Export Evaluasi & Laporan Lengkap
    st.markdown("---")
    ex1, ex2 = st.columns(2)
    with ex1:
        st.download_button(
            "Export Hasil Evaluasi Model (Excel)",
            data=export_evaluation_excel(latest_run, interp["text"]),
            file_name=f"Evaluasi_{ds['dataset_name'].replace(' ', '_')}_Run{latest_run['id']}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
    with ex2:
        raw_df = get_dataset_rows(ds["id"])
        prep_df = get_preprocessing_results(ds["id"])
        split_df = get_split_predictions_df(int(latest_run["id"]))
        assumptions_df = compute_historical_monthly_assumptions(ds["id"])
        batches_df = list_prediction_batches(ds["id"])
        latest_pred_df = get_prediction_batch_details(batches_df.iloc[0]["batch_id"]) if not batches_df.empty else None
        st.download_button(
            "Download Laporan Lengkap Hasil Penelitian (Excel)",
            data=export_full_research_report(
                ds, raw_df, prep_df, split_df, latest_run, assumptions_df, latest_pred_df, interp["text"]
            ),
            file_name=f"Laporan_Penelitian_SIPAB_{ds['dataset_name'].replace(' ', '_')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
