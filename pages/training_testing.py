import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import DEFAULT_TEST_MONTHS, THEME_COLORS
from services.data_service import format_month_id
from services.export_service import export_training_testing_excel
from services.preprocessing_service import get_preprocessing_results, run_preprocessing
from services.random_forest_service import (
    determine_chronological_split,
    get_feature_importances,
    get_latest_model_run,
    get_selected_model_config,
    get_split_predictions_df,
    run_testing,
    run_training,
)
from ui_helpers import render_kpi_card, render_page_header, require_active_dataset


def render() -> None:
    render_page_header(
        "Training & Testing Model",
        "Pembagian dataset secara kronologis, pelatihan Random Forest Regression, dan pengujian terhadap Baseline Naive",
    )

    ds = require_active_dataset()
    if ds is None:
        return

    prep_df = get_preprocessing_results(ds["id"])
    if prep_df.empty:
        st.info("Data preprocessing belum tersedia. Klik tombol di bawah untuk menjalankan preprocessing terlebih dahulu.")
        if st.button("Jalankan Preprocessing Sekarang", type="primary"):
            run_preprocessing(ds["id"])
            st.rerun()
        return

    cfg = get_selected_model_config()
    total_prep = len(prep_df)
    default_train, default_test = determine_chronological_split(total_prep)

    st.subheader("Konfigurasi Model & Pembagian Kronologis")
    c_info1, c_info2 = st.columns(2)
    with c_info1:
        st.markdown(
            f"""
            **Konfigurasi Aktif ({cfg.get('config_name', 'Random Forest')}):**
            - `n_estimators` = `{cfg['n_estimators']}`
            - `max_depth` = `{cfg['max_depth']}`
            - `min_samples_split` = `{cfg['min_samples_split']}`
            - `min_samples_leaf` = `{cfg['min_samples_leaf']}`
            - `random_state` = `{cfg['random_state']}`
            """
        )
    with c_info2:
        use_custom_split = st.checkbox(
            "Ubah jumlah bulan testing secara manual (default penelitian: 24 bulan terakhir)",
            value=False,
        )
        if use_custom_split and total_prep >= 5:
            req_test = st.number_input(
                "Jumlah Data Testing (bulan terakhir)",
                min_value=1,
                max_value=total_prep - 2,
                value=min(DEFAULT_TEST_MONTHS, total_prep - 2),
                step=1,
            )
            train_sz, test_sz = determine_chronological_split(total_prep, int(req_test))
        else:
            train_sz, test_sz = default_train, default_test

        train_start = format_month_id(prep_df.iloc[0]["target_month"])
        train_end = format_month_id(prep_df.iloc[train_sz - 1]["target_month"])
        test_start = format_month_id(prep_df.iloc[train_sz]["target_month"])
        test_end = format_month_id(prep_df.iloc[-1]["target_month"])
        st.markdown(
            f"""
            **Pembagian Kronologis (Bukan Acak):**
            - Total Pasangan Preprocessing: **{total_prep}**
            - Training: **{train_sz} data** (Target {train_start} – {train_end})
            - Testing: **{test_sz} data** (Target {test_start} – {test_end})
            """
        )

    latest_run = get_latest_model_run(ds["id"], require_tested=False)

    if latest_run and latest_run.get("is_outdated") == 1:
        st.warning("Dataset telah berubah sejak training terakhir. Jalankan ulang **Jalankan Training** dan **Jalankan Testing**.")

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("Jalankan Training", type="primary", use_container_width=True):
            with st.spinner("Melatih Random Forest Regression..."):
                trained_run = run_training(ds["id"], requested_test_size=test_sz)
            st.session_state["show_tt_results"] = True
            st.success(
                f"Training selesai (ID Run #{trained_run['id']}). "
                f"Training: {trained_run['train_size']} data, Testing siap uji: {trained_run['test_size']} data. "
                "Klik **Jalankan Testing** untuk memprediksi data testing."
            )
            latest_run = trained_run
    with b2:
        can_test = latest_run is not None and latest_run.get("is_outdated", 0) == 0
        if st.button("Jalankan Testing", use_container_width=True, disabled=not can_test):
            with st.spinner("Menjalankan pengujian pada data testing..."):
                tested_run = run_testing(int(latest_run["id"]))
            st.session_state["show_tt_results"] = True
            st.success("Testing selesai! Hasil prediksi dan metrik evaluasi telah disimpan ke database.")
            latest_run = tested_run
    with b3:
        if st.button("Lihat Hasil", use_container_width=True):
            st.session_state["show_tt_results"] = True
    with b4:
        if latest_run:
            all_split_df = get_split_predictions_df(int(latest_run["id"]))
            st.download_button(
                "Export Hasil Training dan Testing",
                data=export_training_testing_excel(all_split_df, latest_run),
                file_name=f"Training_Testing_{ds['dataset_name'].replace(' ', '_')}_Run{latest_run['id']}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

    if latest_run is None:
        st.info("Belum ada riwayat training pada dataset ini. Klik **Jalankan Training** terlebih dahulu.")
        return

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Model Run ID", f"#{latest_run['id']}", latest_run["created_at"])
    with k2:
        render_kpi_card("Jumlah Data Training", f"{latest_run['train_size']} Data", f"{train_start} – {train_end}")
    with k3:
        render_kpi_card("Jumlah Data Testing", f"{latest_run['test_size']} Data", f"{test_start} – {test_end}")
    with k4:
        status_txt = "Sudah Diuji" if latest_run.get("mae") is not None else "Menunggu Testing"
        render_kpi_card("Status Pengujian", status_txt, "Standar penelitian" if latest_run["is_research_default"] else "Eksperimen")

    if not st.session_state.get("show_tt_results", True):
        return

    test_df = get_split_predictions_df(int(latest_run["id"]), split_set="Testing")
    if test_df.empty or test_df["rf_prediction"].isna().all():
        st.info("Model telah dilatih. Klik **Jalankan Testing** untuk melihat perbandingan prediksi Random Forest vs Baseline Naive pada data testing.")
        return

    st.subheader("Tabel Perbandingan Hasil Prediksi Data Testing")
    disp = test_df[
        [
            "target_month_label",
            "actual_price",
            "rf_prediction",
            "naive_prediction",
            "rf_abs_error",
            "naive_abs_error",
        ]
    ].rename(
        columns={
            "target_month_label": "Bulan Target",
            "actual_price": "Harga Aktual",
            "rf_prediction": "Prediksi Random Forest",
            "naive_prediction": "Prediksi Baseline",
            "rf_abs_error": "Error RF",
            "naive_abs_error": "Error Baseline",
        }
    )
    for col in ["Harga Aktual", "Prediksi Random Forest", "Prediksi Baseline", "Error RF", "Error Baseline"]:
        disp[col] = disp[col].map(lambda v: round(float(v), 2))
    st.dataframe(disp, use_container_width=True, hide_index=True)

    c_chart1, c_chart2 = st.columns([2, 1])
    with c_chart1:
        st.subheader("Grafik Prediksi Testing vs Harga Aktual")
        plot_df = test_df.copy()
        plot_df["Bulan Target"] = pd.to_datetime(plot_df["target_month"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=plot_df["Bulan Target"], y=plot_df["actual_price"], mode="lines+markers", name="Harga Aktual", line=dict(color=THEME_COLORS["primary_dark"], width=3)))
        fig.add_trace(go.Scatter(x=plot_df["Bulan Target"], y=plot_df["rf_prediction"], mode="lines+markers", name="Prediksi Random Forest", line=dict(color=THEME_COLORS["secondary"], width=2.5, dash="dash")))
        fig.add_trace(go.Scatter(x=plot_df["Bulan Target"], y=plot_df["naive_prediction"], mode="lines", name="Prediksi Baseline Naive", line=dict(color="#94A3B8", width=1.8, dash="dot")))
        fig.update_layout(height=360, yaxis_title="Harga (Rp)", hovermode="x unified", margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c_chart2:
        st.subheader("Kepentingan Variabel (Feature Importance)")
        fi_df = get_feature_importances(int(latest_run["id"]))
        if not fi_df.empty:
            fig_fi = px.bar(
                fi_df,
                x="Kepentingan",
                y="Variabel",
                orientation="h",
                text_auto=".3f",
                color_discrete_sequence=[THEME_COLORS["primary"]],
            )
            fig_fi.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(fig_fi, use_container_width=True)
