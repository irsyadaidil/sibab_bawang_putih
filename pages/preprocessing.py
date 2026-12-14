import streamlit as st

from services.export_service import export_preprocessing_excel
from services.preprocessing_service import get_preprocessing_results, run_preprocessing
from ui_helpers import render_kpi_card, render_page_header, require_active_dataset


def render() -> None:
    render_page_header(
        "Preprocessing Data",
        "Pembentukan pasangan data bulan t dan bulan t+1 (lag time-series) sesuai struktur workbook penelitian",
    )

    ds = require_active_dataset()
    if ds is None:
        return

    with st.expander("Ketentuan Seleksi Variabel & Tahapan Preprocessing Penelitian", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                """
                **Variabel Input (X):**
                - **X1**: Harga bawang putih bulan `t` (`Garlic Price`)
                - **X2**: Curah hujan bulan `t` (`Rainfall mm`)
                - **X3**: Jumlah hari hujan bulan `t` (`Number of Rainy Days`)
                - **X4**: Inflasi bulan `t` (`Inflation`)
                - **X5**: Nomor bulan target `t+1` (1–12)
                """
            )
        with c2:
            st.markdown(
                """
                **Variabel Target (Y):**
                - **Y**: Harga bawang putih bulan `t+1`

                **Variabel Tidak Digunakan pada Model Utama:**
                - Harga cabai rawit, Harga cabai merah, Harga bawang merah.
                """
            )

    prep_df = get_preprocessing_results(ds["id"])

    b1, b2, b3 = st.columns([1.5, 1.2, 1.5])
    with b1:
        if st.button("Jalankan Preprocessing", type="primary", use_container_width=True):
            try:
                res = run_preprocessing(ds["id"])
                st.session_state["show_prep_table"] = True
                if res["gaps"]:
                    st.warning(f"Catatan jeda bulan terdeteksi pada pasangan: {', '.join(res['gaps'][:5])}")
                st.success(
                    f"Preprocessing selesai: **{res['raw_count']}** baris data asli menghasilkan "
                    f"**{res['preprocessed_count']}** pasangan data (t → t+1)."
                )
                prep_df = res["df"]
            except ValueError as ve:
                st.error(str(ve))
    with b2:
        if st.button("Lihat Hasil", use_container_width=True):
            st.session_state["show_prep_table"] = True
    with b3:
        if not prep_df.empty:
            st.download_button(
                "Export Hasil Preprocessing",
                data=export_preprocessing_excel(prep_df),
                file_name=f"Preprocessing_{ds['dataset_name'].replace(' ', '_')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Jumlah Data Sebelum Preprocessing", f"{ds['total_rows']} Baris", "Dataset Asli (kronologis)")
    with k2:
        render_kpi_card("Jumlah Data Sesudah Preprocessing", f"{len(prep_df)} Pasangan", "Pasangan bulan t → t+1")
    with k3:
        selisih = ds["total_rows"] - len(prep_df) if not prep_df.empty else 0
        render_kpi_card("Status Pasangan Data", "Siap Training" if not prep_df.empty else "Belum Dijalankan", f"Pengurangan lag 1 bulan: {selisih}")

    if prep_df.empty:
        st.info("Hasil preprocessing belum tersedia. Klik **Jalankan Preprocessing** untuk membentuk pasangan data t → t+1.")
        return

    show_table = st.session_state.get("show_prep_table", True)
    if show_table:
        st.subheader("Tabel Hasil Preprocessing")
        disp = prep_df[
            [
                "feature_month_label",
                "target_month_label",
                "x1",
                "x2",
                "x3",
                "x4",
                "x5",
                "y",
            ]
        ].rename(
            columns={
                "feature_month_label": "Feature Month",
                "target_month_label": "Target Month",
                "x1": "Garlic Price (t)",
                "x2": "Rainfall (t)",
                "x3": "Rainy Days (t)",
                "x4": "Inflation (t)",
                "x5": "Target Month Number",
                "y": "Actual Garlic Price (t+1)",
            }
        )
        st.dataframe(disp, use_container_width=True, hide_index=True)
