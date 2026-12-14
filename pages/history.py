import pandas as pd
import streamlit as st

from services.data_service import format_month_id
from services.export_service import export_prediction_excel
from services.prediction_service import (
    delete_prediction_batch,
    get_prediction_batch_details,
    list_prediction_batches,
)
from ui_helpers import format_rp, render_page_header


def render() -> None:
    render_page_header(
        "Riwayat Prediksi",
        "Telusuri seluruh aktivitas prediksi yang tersimpan beserta dataset, parameter model, dan metode asumsi",
    )

    batches_df = list_prediction_batches()
    if batches_df.empty:
        st.info("Belum ada riwayat prediksi yang tersimpan di database.")
        return

    search_q = st.text_input(
        "Cari Riwayat (nama dataset, metode asumsi, batch ID, atau model)",
        placeholder="Ketik kata kunci pencarian...",
    )

    batches_df["periode_prediksi"] = batches_df.apply(
        lambda r: format_month_id(r["start_month"])
        if r["start_month"] == r["end_month"]
        else f"{format_month_id(r['start_month'])} – {format_month_id(r['end_month'])}",
        axis=1,
    )
    batches_df["jenis_lbl"] = batches_df["prediction_type"].map(
        {"single": "1 Bulan", "recursive_12m": "12 Bulan Berantai"}
    ).fillna(batches_df["prediction_type"])

    if search_q.strip():
        q = search_q.strip().lower()
        mask = (
            batches_df["batch_id"].str.lower().str.contains(q, na=False)
            | batches_df["dataset_name"].str.lower().str.contains(q, na=False)
            | batches_df["assumption_method"].str.lower().str.contains(q, na=False)
            | batches_df["model_name"].str.lower().str.contains(q, na=False)
            | batches_df["periode_prediksi"].str.lower().str.contains(q, na=False)
        )
        batches_df = batches_df[mask].reset_index(drop=True)

    if batches_df.empty:
        st.warning("Tidak ada riwayat yang cocok dengan kata kunci pencarian.")
        return

    summary_disp = batches_df[
        [
            "created_at",
            "dataset_name",
            "jenis_lbl",
            "periode_prediksi",
            "total_months",
            "assumption_method",
            "model_name",
            "model_run_id",
            "avg_predicted_price",
            "batch_id",
        ]
    ].rename(
        columns={
            "created_at": "Tanggal & Waktu",
            "dataset_name": "Dataset",
            "jenis_lbl": "Jenis",
            "periode_prediksi": "Periode Prediksi",
            "total_months": "Jumlah Bulan",
            "assumption_method": "Metode Asumsi",
            "model_name": "Model",
            "model_run_id": "Versi Run",
            "avg_predicted_price": "Rata-rata Prediksi (Rp)",
            "batch_id": "Batch ID",
        }
    )
    summary_disp["Rata-rata Prediksi (Rp)"] = summary_disp["Rata-rata Prediksi (Rp)"].map(lambda x: f"{x:,.2f}")
    st.dataframe(summary_disp, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Detail, Export, & Hapus Riwayat")

    batch_options = {
        f"[{r['created_at']}] {r['dataset_name']} — {r['periode_prediksi']} ({r['jenis_lbl']}) | {r['batch_id']}": r["batch_id"]
        for _, r in batches_df.iterrows()
    }
    selected_lbl = st.selectbox("Pilih Riwayat Prediksi", list(batch_options.keys()))
    selected_batch_id = batch_options[selected_lbl]

    detail_df = get_prediction_batch_details(selected_batch_id)
    if not detail_df.empty:
        first = detail_df.iloc[0]
        st.markdown(
            f"""
            - **Waktu Prediksi:** {first['created_at']}
            - **Dataset:** {first['dataset_name']}
            - **Versi Model Run:** #{first['model_run_id']} ({first['model_name']})
            - **Parameter Random Forest:** `n_estimators={first['n_estimators']}, max_depth={first['max_depth']}, min_samples_split={first['min_samples_split']}, min_samples_leaf={first['min_samples_leaf']}, random_state={first['random_state']}`
            - **Metode Asumsi Variabel:** {first['assumption_method']}
            """
        )

        disp_det = detail_df[
            [
                "prediction_month_label",
                "feature_month_label",
                "input_price",
                "rainfall",
                "rainy_days",
                "inflation",
                "target_month_number",
                "predicted_price",
                "input_source",
            ]
        ].rename(
            columns={
                "prediction_month_label": "Bulan Prediksi",
                "feature_month_label": "Bulan Fitur",
                "input_price": "Harga Input (t)",
                "rainfall": "Rainfall (t)",
                "rainy_days": "Hari Hujan (t)",
                "inflation": "Inflasi (t)",
                "target_month_number": "No. Bulan",
                "predicted_price": "Hasil Prediksi (Rp)",
                "input_source": "Sumber Input",
            }
        )
        st.dataframe(disp_det, use_container_width=True, hide_index=True)

        c_dl, c_del = st.columns([1.5, 1.5])
        with c_dl:
            st.download_button(
                "Unduh Hasil Prediksi (Excel)",
                data=export_prediction_excel(detail_df, title="Riwayat Prediksi"),
                file_name=f"Riwayat_Prediksi_{selected_batch_id}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with c_del:
            confirm_del = st.checkbox("Konfirmasi hapus riwayat ini", key=f"del_{selected_batch_id}")
            if st.button("Hapus Riwayat Terpilih", disabled=not confirm_del, use_container_width=True):
                delete_prediction_batch(selected_batch_id)
                st.success("Riwayat prediksi berhasil dihapus.")
                st.rerun()
