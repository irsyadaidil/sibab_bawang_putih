import pandas as pd
import streamlit as st

from config import RESEARCH_RF_PARAMS
from services.data_service import get_active_dataset, get_dataset_rows
from services.evaluation_service import generate_evaluation_interpretation
from services.export_service import export_full_research_report
from services.prediction_service import (
    compute_historical_monthly_assumptions,
    get_prediction_batch_details,
    list_prediction_batches,
)
from services.preprocessing_service import get_preprocessing_results
from services.random_forest_service import (
    create_experiment_config,
    get_latest_model_run,
    get_selected_model_config,
    get_split_predictions_df,
    list_model_configs,
    select_model_config,
)
from ui_helpers import render_page_header


def render() -> None:
    render_page_header(
        "Pengaturan Model",
        "Konfigurasi hyperparameter Random Forest Regression (konfigurasi utama penelitian tetap terjaga dan terpisah dari eksperimen)",
    )

    st.subheader("1. Parameter Utama Penelitian (Terkunci / Acuan Workbook)")
    st.info(
        f"Konfigurasi utama penelitian: "
        f"`n_estimators={RESEARCH_RF_PARAMS['n_estimators']}`, "
        f"`max_depth={RESEARCH_RF_PARAMS['max_depth']}`, "
        f"`min_samples_split={RESEARCH_RF_PARAMS['min_samples_split']}`, "
        f"`min_samples_leaf={RESEARCH_RF_PARAMS['min_samples_leaf']}`, "
        f"`random_state={RESEARCH_RF_PARAMS['random_state']}`. "
        "Konfigurasi ini tidak dapat ditimpa. Perubahan parameter hanya disimpan sebagai konfigurasi eksperimen baru."
    )

    configs = list_model_configs()
    selected_cfg = get_selected_model_config()

    st.subheader("2. Pilih Konfigurasi Aktif untuk Training Berikutnya")
    cfg_df = pd.DataFrame(configs)[
        [
            "id",
            "config_name",
            "is_research_default",
            "is_selected",
            "n_estimators",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "random_state",
            "created_at",
        ]
    ].rename(
        columns={
            "id": "ID",
            "config_name": "Nama Konfigurasi",
            "is_research_default": "Utama Penelitian",
            "is_selected": "Aktif",
            "n_estimators": "n_estimators",
            "max_depth": "max_depth",
            "min_samples_split": "min_samples_split",
            "min_samples_leaf": "min_samples_leaf",
            "random_state": "random_state",
            "created_at": "Dibuat Pada",
        }
    )
    st.dataframe(cfg_df, use_container_width=True, hide_index=True)

    cfg_map = {f"[{c['id']}] {c['config_name']}": int(c["id"]) for c in configs}
    cur_idx = 0
    for i, c in enumerate(configs):
        if c["id"] == selected_cfg.get("id"):
            cur_idx = i
            break
    chosen_cfg_lbl = st.selectbox("Pilih Konfigurasi Model", list(cfg_map.keys()), index=cur_idx)
    if st.button("Gunakan Konfigurasi Terpilih", type="primary"):
        select_model_config(cfg_map[chosen_cfg_lbl])
        st.success("Konfigurasi aktif diperbarui. Jalankan Training & Testing untuk melatih model dengan konfigurasi ini.")
        st.rerun()

    st.markdown("---")
    st.subheader("3. Buat Konfigurasi Eksperimen Baru (Opsional)")
    with st.form("form_new_exp_cfg"):
        ec1, ec2, ec3 = st.columns(3)
        with ec1:
            exp_name = st.text_input("Nama Konfigurasi Eksperimen", placeholder="Misal: Eksperimen Depth 8")
            n_est = st.number_input("n_estimators", min_value=10, max_value=1000, value=100, step=10)
        with ec2:
            use_max_depth = st.checkbox("Batasi max_depth", value=True)
            m_depth = st.number_input("max_depth", min_value=1, max_value=50, value=8, step=1, disabled=not use_max_depth)
            min_split = st.number_input("min_samples_split", min_value=2, max_value=50, value=2, step=1)
        with ec3:
            min_leaf = st.number_input("min_samples_leaf", min_value=1, max_value=50, value=2, step=1)
            r_state = st.number_input("random_state", min_value=0, max_value=9999, value=42, step=1)
            activate_new = st.checkbox("Langsung aktifkan konfigurasi ini", value=True)

        if st.form_submit_button("Simpan sebagai Konfigurasi Eksperimen Baru"):
            if not exp_name.strip():
                st.error("Nama konfigurasi eksperimen wajib diisi.")
            else:
                create_experiment_config(
                    config_name=exp_name.strip(),
                    n_estimators=int(n_est),
                    max_depth=int(m_depth) if use_max_depth else None,
                    min_samples_split=int(min_split),
                    min_samples_leaf=int(min_leaf),
                    random_state=int(r_state),
                    select_after_create=activate_new,
                )
                st.success(f"Konfigurasi eksperimen '{exp_name.strip()}' berhasil disimpan tanpa mengubah konfigurasi utama penelitian.")
                st.rerun()

    st.markdown("---")
    st.subheader("4. Export Laporan Lengkap Hasil Penelitian")
    ds = get_active_dataset()
    if ds and ds["total_rows"] > 0:
        latest_run = get_latest_model_run(ds["id"], require_tested=True)
        if latest_run:
            raw_df = get_dataset_rows(ds["id"])
            prep_df = get_preprocessing_results(ds["id"])
            split_df = get_split_predictions_df(int(latest_run["id"]))
            assumptions_df = compute_historical_monthly_assumptions(ds["id"])
            batches_df = list_prediction_batches(ds["id"])
            latest_pred_df = get_prediction_batch_details(batches_df.iloc[0]["batch_id"]) if not batches_df.empty else None
            interp = generate_evaluation_interpretation(
                {"mae": latest_run["mae"], "rmse": latest_run["rmse"], "r2": latest_run["r2"]},
                {"mae": latest_run["baseline_mae"], "rmse": latest_run["baseline_rmse"], "r2": latest_run["baseline_r2"]},
            )
            st.download_button(
                "Download Laporan Lengkap Hasil Penelitian (Excel)",
                data=export_full_research_report(
                    ds, raw_df, prep_df, split_df, latest_run, assumptions_df, latest_pred_df, interp["text"]
                ),
                file_name=f"Laporan_Lengkap_SIPAB_{ds['dataset_name'].replace(' ', '_')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
            )
        else:
            st.info("Jalankan Training & Testing terlebih dahulu untuk mengunduh laporan lengkap hasil penelitian.")
    else:
        st.info("Belum ada dataset aktif untuk dibuatkan laporan.")
