import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import THEME_COLORS
from services.data_service import format_month_id, get_active_dataset, get_dataset_rows
from services.evaluation_service import generate_evaluation_interpretation
from services.prediction_service import (
    get_prediction_batch_details,
    get_total_prediction_count,
    list_prediction_batches,
)
from services.preprocessing_service import get_preprocessing_results, run_preprocessing
from services.random_forest_service import (
    get_latest_model_run,
    get_selected_model_config,
    get_split_predictions_df,
    run_training_and_testing,
)
from ui_helpers import format_rp, render_kpi_card, render_page_header


def render() -> None:
    render_page_header(
        "Dashboard Utama",
        "Ringkasan dataset, performa Random Forest Regression, Baseline Naive, dan hasil prediksi harga bawang putih",
    )

    ds = get_active_dataset()
    if ds is None or ds["total_rows"] == 0:
        st.info(
            "Belum ada dataset yang tersimpan atau dataset aktif masih kosong. "
            "Silakan unggah dataset terlebih dahulu pada menu **Dataset**."
        )
        return

    raw_df = get_dataset_rows(ds["id"])
    prep_df = get_preprocessing_results(ds["id"])
    latest_run = get_latest_model_run(ds["id"], require_tested=True)
    selected_cfg = get_selected_model_config()
    pred_count = get_total_prediction_count(ds["id"])
    batches_df = list_prediction_batches(ds["id"])

    if latest_run and latest_run.get("is_outdated") == 1:
        st.warning(
            "Dataset aktif telah diperbarui sejak training model terakhir. "
            "Hasil evaluasi & model sebelumnya ditandai usang. Jalankan ulang proses pipeline agar hasil konsisten."
        )
        if st.button("Proses Ulang Preprocessing, Training & Testing Sekarang", type="primary"):
            with st.spinner("Memproses ulang preprocessing, training, dan testing..."):
                run_preprocessing(ds["id"])
                run_training_and_testing(ds["id"])
            st.success("Pipeline berhasil diperbarui dengan dataset terbaru.")
            st.rerun()

    # 8 Kartu Statistik
    last_price = float(raw_df["garlic_price_used"].iloc[-1]) if not raw_df.empty else None
    last_month_lbl = format_month_id(raw_df["month"].iloc[-1]) if not raw_df.empty else "-"
    periode_lbl = f"{format_month_id(ds['start_period'])} – {format_month_id(ds['end_period'])}"

    train_str = str(latest_run["train_size"]) if latest_run else "Belum dijalankan"
    test_str = str(latest_run["test_size"]) if latest_run else "Belum dijalankan"
    eval_str = (
        f"MAE {latest_run['mae']:,.2f} | R² {latest_run['r2']:.4f}"
        if latest_run and latest_run.get("mae") is not None
        else "Belum diuji"
    )
    eval_sub = (
        f"RMSE: {latest_run['rmse']:,.2f}"
        if latest_run and latest_run.get("rmse") is not None
        else "Jalankan Training & Testing"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Jumlah Data", f"{ds['total_rows']} Bulan", f"Pasangan preprocessing: {len(prep_df)}")
    with c2:
        render_kpi_card("Periode Dataset", periode_lbl, ds["dataset_name"])
    with c3:
        render_kpi_card("Data Training", train_str, "Pembagian kronologis")
    with c4:
        render_kpi_card("Data Testing", test_str, "Data uji kronologis")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_kpi_card(
            "Algoritma Model",
            "Random Forest",
            f"n_estimators={selected_cfg['n_estimators']}, max_depth={selected_cfg['max_depth']}",
        )
    with c6:
        render_kpi_card("Jumlah Hasil Prediksi", f"{pred_count} Bulan", f"{len(batches_df)} sesi prediksi")
    with c7:
        render_kpi_card("Harga Bawang Putih Terakhir", format_rp(last_price), f"Periode: {last_month_lbl}")
    with c8:
        render_kpi_card("Evaluasi Model Terakhir", eval_str, eval_sub)

    st.markdown("---")

    # Baris Visualisasi 1: A & B
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("A. Perkembangan Harga Bawang Putih (Aktual)")
        chart_df = raw_df.copy()
        chart_df["Bulan"] = pd.to_datetime(chart_df["month"])
        fig_a = px.line(
            chart_df,
            x="Bulan",
            y="garlic_price_used",
            markers=True,
            labels={"Bulan": "Bulan & Tahun", "garlic_price_used": "Harga Bawang Putih (Rp)"},
            color_discrete_sequence=[THEME_COLORS["primary_dark"]],
        )
        fig_a.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified")
        st.plotly_chart(fig_a, use_container_width=True)

    with col_b:
        st.subheader("B. Harga Aktual vs Prediksi Random Forest (Testing)")
        if latest_run:
            test_df = get_split_predictions_df(latest_run["id"], split_set="Testing")
            if not test_df.empty and test_df["rf_prediction"].notna().any():
                test_df["Bulan Target"] = pd.to_datetime(test_df["target_month"])
                fig_b = go.Figure()
                fig_b.add_trace(
                    go.Scatter(
                        x=test_df["Bulan Target"],
                        y=test_df["actual_price"],
                        mode="lines+markers",
                        name="Harga Aktual",
                        line=dict(color=THEME_COLORS["primary_dark"], width=3),
                    )
                )
                fig_b.add_trace(
                    go.Scatter(
                        x=test_df["Bulan Target"],
                        y=test_df["rf_prediction"],
                        mode="lines+markers",
                        name="Prediksi Random Forest",
                        line=dict(color=THEME_COLORS["secondary"], width=2.5, dash="dash"),
                    )
                )
                fig_b.add_trace(
                    go.Scatter(
                        x=test_df["Bulan Target"],
                        y=test_df["naive_prediction"],
                        mode="lines",
                        name="Baseline Naive",
                        line=dict(color="#94A3B8", width=1.8, dash="dot"),
                    )
                )
                fig_b.update_layout(
                    height=360,
                    margin=dict(l=10, r=10, t=20, b=10),
                    yaxis_title="Harga (Rp)",
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_b, use_container_width=True)
            else:
                st.info("Model belum diuji. Buka menu **Training & Testing** untuk menjalankan pengujian.")
        else:
            st.info("Belum ada hasil training & testing untuk dataset ini.")

    # Baris Visualisasi 2: C & D
    col_c, col_d = st.columns(2)

    with col_c:
        st.subheader("C. Perbandingan Performa Random Forest vs Baseline Naive")
        if latest_run and latest_run.get("mae") is not None:
            comp_df = pd.DataFrame(
                {
                    "Metrik": ["MAE (Rp)", "MAE (Rp)", "RMSE (Rp)", "RMSE (Rp)"],
                    "Model": ["Random Forest", "Baseline Naive", "Random Forest", "Baseline Naive"],
                    "Nilai": [
                        latest_run["mae"],
                        latest_run["baseline_mae"],
                        latest_run["rmse"],
                        latest_run["baseline_rmse"],
                    ],
                }
            )
            fig_c = px.bar(
                comp_df,
                x="Metrik",
                y="Nilai",
                color="Model",
                barmode="group",
                text_auto=".2f",
                color_discrete_map={
                    "Random Forest": THEME_COLORS["primary"],
                    "Baseline Naive": "#94A3B8",
                },
            )
            fig_c.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_c, use_container_width=True)

            interp = generate_evaluation_interpretation(
                {"mae": latest_run["mae"], "rmse": latest_run["rmse"], "r2": latest_run["r2"]},
                {
                    "mae": latest_run["baseline_mae"],
                    "rmse": latest_run["baseline_rmse"],
                    "r2": latest_run["baseline_r2"],
                },
            )
            st.caption(interp["text"])
        else:
            st.info("Belum ada metrik evaluasi. Jalankan **Training & Testing** terlebih dahulu.")

    with col_d:
        st.subheader("D. Ringkasan Hasil Prediksi Harga Bawang Putih")
        if not batches_df.empty:
            latest_batch = batches_df.iloc[0]
            detail_df = get_prediction_batch_details(latest_batch["batch_id"])
            if not detail_df.empty:
                detail_df["Bulan Prediksi"] = pd.to_datetime(detail_df["prediction_month"])
                fig_d = px.line(
                    detail_df,
                    x="Bulan Prediksi",
                    y="predicted_price",
                    markers=True,
                    labels={"Bulan Prediksi": "Bulan Target", "predicted_price": "Prediksi Harga (Rp)"},
                    color_discrete_sequence=[THEME_COLORS["secondary"]],
                )
                fig_d.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_d, use_container_width=True)

                show_df = detail_df[["prediction_month_label", "predicted_price", "input_source"]].rename(
                    columns={
                        "prediction_month_label": "Bulan Target",
                        "predicted_price": "Prediksi (Rp)",
                        "input_source": "Sumber Input",
                    }
                )
                show_df["Prediksi (Rp)"] = show_df["Prediksi (Rp)"].map(lambda x: f"{x:,.2f}")
                st.dataframe(show_df, use_container_width=True, hide_index=True, height=180)
        else:
            st.info("Belum ada riwayat prediksi untuk dataset aktif. Buka menu **Prediksi Harga** untuk membuat prediksi.")
