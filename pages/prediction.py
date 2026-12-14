import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import INDONESIAN_MONTHS, THEME_COLORS
from services.data_service import format_month_id, get_dataset_rows
from services.export_service import export_prediction_excel
from services.prediction_service import (
    build_default_12m_assumptions,
    compare_2024_with_workbook,
    compute_historical_monthly_assumptions,
    predict_recursive_12_months,
    predict_single_month,
)
from ui_helpers import format_rp, render_kpi_card, render_page_header, require_active_dataset


def render() -> None:
    render_page_header(
        "Prediksi Harga Bawang Putih",
        "Prediksi satu bulan ke depan dan prediksi berantai (recursive forecasting) 12 bulan ke depan",
    )

    ds = require_active_dataset()
    if ds is None:
        return

    raw_df = get_dataset_rows(ds["id"])
    if len(raw_df) < 2:
        st.warning("Dataset minimal memerlukan 2 baris data untuk melakukan pelatihan model dan prediksi.")
        return

    raw_df["month_ts"] = pd.to_datetime(raw_df["month"])
    raw_df = raw_df.sort_values("month_ts").reset_index(drop=True)
    last_row = raw_df.iloc[-1]
    next_month_ts = last_row["month_ts"] + pd.DateOffset(months=1)

    tab_single, tab_year = st.tabs(["A. Prediksi Satu Bulan ke Depan", "B. Prediksi Satu Tahun (12 Bulan Berantai)"])

    # === TAB A: PREDIKSI 1 BULAN ===
    with tab_single:
        st.subheader("Formulir Prediksi Satu Bulan ke Depan")
        st.caption(
            f"Nilai awal di bawah terisi otomatis dari bulan terakhir dataset (**{format_month_id(last_row['month'])}**) "
            "dan dapat Anda sesuaikan."
        )

        with st.form("form_single_pred"):
            sc1, sc2 = st.columns(2)
            with sc1:
                in_price = st.number_input(
                    "Harga Bawang Putih Bulan Sebelumnya (Rp)",
                    min_value=0.0,
                    value=float(last_row["garlic_price_used"]),
                    step=100.0,
                )
                in_rain = st.number_input(
                    "Curah Hujan / Rainfall (mm)",
                    min_value=0.0,
                    value=float(last_row["rainfall"]),
                    step=1.0,
                )
                in_days = st.number_input(
                    "Jumlah Hari Hujan",
                    min_value=0.0,
                    max_value=31.0,
                    value=float(last_row["rainy_days"]),
                    step=1.0,
                )
            with sc2:
                in_inf = st.number_input(
                    "Inflasi (%)",
                    value=float(last_row["inflation"]),
                    step=0.01,
                    format="%.4f",
                )
                target_year = st.number_input(
                    "Tahun Target",
                    min_value=2016,
                    max_value=2050,
                    value=int(next_month_ts.year),
                    step=1,
                )
                target_month_num = st.selectbox(
                    "Bulan Target",
                    list(INDONESIAN_MONTHS.keys()),
                    index=int(next_month_ts.month) - 1,
                    format_func=lambda m: f"{m} — {INDONESIAN_MONTHS[m]}",
                )

            submit_single = st.form_submit_button("Hitung Prediksi 1 Bulan", type="primary")

        if submit_single:
            target_str = f"{int(target_year):04d}-{int(target_month_num):02d}-01"
            with st.spinner("Menjalankan prediksi Random Forest..."):
                res = predict_single_month(
                    dataset_id=ds["id"],
                    input_price=in_price,
                    rainfall=in_rain,
                    rainy_days=in_days,
                    inflation=in_inf,
                    target_month_str=target_str,
                    feature_month_str=str(last_row["month"]),
                    input_source="Input manual",
                )
            st.session_state["last_single_pred"] = res
            st.success(f"Prediksi harga untuk **{res['prediction_month_label']}** berhasil dihitung dan disimpan ke riwayat!")

        single_res = st.session_state.get("last_single_pred")
        if single_res:
            mr = single_res["model_run"]
            k1, k2, k3 = st.columns(3)
            with k1:
                render_kpi_card("Bulan Prediksi", single_res["prediction_month_label"], f"Target bulan ke-{single_res['target_month_number']}")
            with k2:
                render_kpi_card("Harga Bawang Putih Prediksi", format_rp(single_res["predicted_price"], 2), f"Batch: {single_res['batch_id']}")
            with k3:
                render_kpi_card(
                    "Model yang Digunakan",
                    mr["model_name"],
                    f"n_estimators={mr['n_estimators']}, max_depth={mr['max_depth']}, random_state={mr['random_state']}",
                )

            st.markdown("**Variabel Input yang Digunakan:**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Harga Bawang Putih (t)": single_res["input_price"],
                            "Curah Hujan (t)": single_res["rainfall"],
                            "Jumlah Hari Hujan (t)": single_res["rainy_days"],
                            "Inflasi (t)": single_res["inflation"],
                            "Nomor Bulan Target": single_res["target_month_number"],
                            "Sumber Input": single_res["input_source"],
                        }
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    # === TAB B: PREDIKSI 12 BULAN BERANTAI ===
    with tab_year:
        st.subheader("Prediksi 12 Bulan ke Depan (Recursive Forecasting)")
        st.info(
            "Mekanisme sesuai workbook penelitian: Bulan target ke-1 menggunakan data aktual terakhir dataset "
            f"(**{format_month_id(last_row['month'])}**). Hasil prediksi kemudian digunakan sebagai harga input (`X1`) "
            "untuk bulan berikutnya secara berantai hingga 12 bulan."
        )

        method_choice = st.radio(
            "Pilih Metode Asumsi Variabel (Rainfall, Hari Hujan, Inflasi untuk bulan fitur ke-2 s/d ke-12):",
            [
                "Rata-rata historis (Standar Workbook Penelitian)",
                "Input manual",
                "Unggah data prakiraan (Excel / CSV)",
            ],
        )

        default_assumptions = build_default_12m_assumptions(ds["id"])
        hist_summary = compute_historical_monthly_assumptions(ds["id"])
        chosen_assumptions = default_assumptions.copy()
        method_label = "Rata-rata historis"

        if method_choice.startswith("Rata-rata historis"):
            method_label = "Rata-rata historis"
            with st.expander("Lihat Tabel Asumsi Rata-Rata Historis Dataset Aktif", expanded=False):
                disp_hist = hist_summary[["month_num", "month_name", "rainfall", "rainy_days", "inflation"]].rename(
                    columns={
                        "month_num": "Nomor Bulan",
                        "month_name": "Bulan",
                        "rainfall": "Rata-rata Rainfall (mm)",
                        "rainy_days": "Rata-rata Hari Hujan",
                        "inflation": "Rata-rata Inflasi",
                    }
                )
                st.dataframe(disp_hist, use_container_width=True, hide_index=True)

            st.caption("Catatan: Nilai asumsi rata-rata historis **bukan data aktual** untuk periode mendatang.")
            preview_as = default_assumptions[
                ["target_month_label", "feature_month_label", "rainfall", "rainy_days", "inflation", "input_source"]
            ].rename(
                columns={
                    "target_month_label": "Bulan Target",
                    "feature_month_label": "Bulan Fitur (t)",
                    "rainfall": "Rainfall (t)",
                    "rainy_days": "Hari Hujan (t)",
                    "inflation": "Inflasi (t)",
                    "input_source": "Sumber Nilai",
                }
            )
            st.dataframe(preview_as, use_container_width=True, hide_index=True)

        elif method_choice == "Input manual":
            method_label = "Input manual"
            st.caption("Edit nilai `Rainfall (t)`, `Hari Hujan (t)`, dan `Inflasi (t)` pada tabel di bawah sesuai skenario Anda:")
            edit_df = default_assumptions[
                ["step", "target_month_label", "feature_month_label", "rainfall", "rainy_days", "inflation"]
            ].copy()
            edited = st.data_editor(
                edit_df,
                disabled=["step", "target_month_label", "feature_month_label"],
                use_container_width=True,
                hide_index=True,
                key="manual_12m_editor",
            )
            chosen_assumptions["rainfall"] = edited["rainfall"].astype(float)
            chosen_assumptions["rainy_days"] = edited["rainy_days"].astype(float)
            chosen_assumptions["inflation"] = edited["inflation"].astype(float)
            chosen_assumptions.loc[0, "input_source"] = f"Data aktual/manual {format_month_id(last_row['month'])}"
            chosen_assumptions.loc[1:, "input_source"] = "Input manual"

        else:
            method_label = "Data prakiraan"
            st.caption("Unggah file `.xlsx` atau `.csv` berisi minimal 12 baris kolom `rainfall`, `rainy_days`, dan `inflation` (berurutan 12 bulan).")
            up_forecast = st.file_uploader("Unggah File Prakiraan", type=["xlsx", "csv"], key="forecast_upload")
            if up_forecast is not None:
                try:
                    fdf = pd.read_excel(up_forecast) if up_forecast.name.endswith(".xlsx") else pd.read_csv(up_forecast)
                    fdf.columns = [str(c).strip().lower() for c in fdf.columns]
                    rain_col = next((c for c in fdf.columns if "rain" in c and "day" not in c or "curah" in c), None)
                    days_col = next((c for c in fdf.columns if "day" in c or "hari" in c), None)
                    inf_col = next((c for c in fdf.columns if "inf" in c), None)
                    if not all([rain_col, days_col, inf_col]) or len(fdf) < 12:
                        st.error("File prakiraan harus memiliki minimal 12 baris serta kolom curah hujan, hari hujan, dan inflasi.")
                    else:
                        chosen_assumptions["rainfall"] = fdf[rain_col].iloc[:12].astype(float).values
                        chosen_assumptions["rainy_days"] = fdf[days_col].iloc[:12].astype(float).values
                        chosen_assumptions["inflation"] = fdf[inf_col].iloc[:12].astype(float).values
                        chosen_assumptions.loc[0, "input_source"] = "Data prakiraan (atau aktual awal)"
                        chosen_assumptions.loc[1:, "input_source"] = "Data prakiraan"
                        st.success("Data prakiraan 12 bulan berhasil dimuat.")
                except Exception as e:
                    st.error(f"Gagal membaca file prakiraan: {e}")

        if st.button("Jalankan Prediksi 12 Bulan ke Depan", type="primary"):
            with st.spinner("Melatih ulang model pada seluruh pasangan data dan menghitung prediksi berantai 12 bulan..."):
                res12 = predict_recursive_12_months(
                    dataset_id=ds["id"],
                    assumption_method=method_label,
                    custom_assumptions_df=chosen_assumptions,
                )
            st.session_state["last_12m_pred"] = res12
            st.success(f"Prediksi 12 bulan berhasil dihitung dan disimpan (Batch: `{res12['batch_id']}`).")

        res12 = st.session_state.get("last_12m_pred")
        if res12:
            rdf = res12["results_df"]
            mr = res12["model_run"]
            st.markdown(
                f"**Model yang Digunakan:** {mr['model_name']} | "
                f"`n_estimators={mr['n_estimators']}, max_depth={mr['max_depth']}, min_samples_split={mr['min_samples_split']}, min_samples_leaf={mr['min_samples_leaf']}, random_state={mr['random_state']}` | "
                f"Metode Asumsi: **{res12['assumption_method']}**"
            )

            disp_12 = rdf[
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
                    "prediction_month_label": "Bulan Target",
                    "feature_month_label": "Bulan Fitur",
                    "input_price": "Harga Input (t)",
                    "rainfall": "Rainfall (t)",
                    "rainy_days": "Hari Hujan (t)",
                    "inflation": "Inflasi (t)",
                    "target_month_number": "No. Bulan",
                    "predicted_price": "Prediksi RF (Rp)",
                    "input_source": "Sumber Input",
                }
            )
            st.dataframe(disp_12, use_container_width=True, hide_index=True)

            # Grafik historis + proyeksi 12 bulan
            fig12 = go.Figure()
            tail_raw = raw_df.tail(24)
            fig12.add_trace(
                go.Scatter(
                    x=tail_raw["month_ts"],
                    y=tail_raw["garlic_price_used"],
                    mode="lines+markers",
                    name="Data Aktual Historis",
                    line=dict(color=THEME_COLORS["primary_dark"], width=2.5),
                )
            )
            fig12.add_trace(
                go.Scatter(
                    x=pd.to_datetime(rdf["prediction_month"]),
                    y=rdf["predicted_price"],
                    mode="lines+markers",
                    name="Prediksi Berantai 12 Bulan",
                    line=dict(color=THEME_COLORS["secondary"], width=3, dash="dash"),
                )
            )
            fig12.update_layout(
                title="Proyeksi Harga Bawang Putih 12 Bulan ke Depan",
                yaxis_title="Harga (Rp)",
                hovermode="x unified",
                height=380,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig12, use_container_width=True)

            # Cek kesesuaian jika target adalah tahun 2024
            if pd.to_datetime(rdf["prediction_month"]).dt.year.eq(2024).all() and res12["assumption_method"] == "Rata-rata historis":
                with st.expander("Verifikasi Kesesuaian Prediksi 2024 dengan Workbook Penelitian", expanded=True):
                    cmp24 = compare_2024_with_workbook(rdf)
                    st.dataframe(cmp24["comparison_df"], use_container_width=True, hide_index=True)
                    if cmp24["all_matched"]:
                        st.success("Seluruh prediksi 12 bulan tahun 2024 **SESUAI** dengan nilai acuan workbook penelitian (selisih ≤ 0.01).")
                    else:
                        st.info("Terdapat perbedaan dengan nilai acuan workbook 2024 (misal karena dataset atau konfigurasi parameter berbeda).")

            # Export Excel
            export_12_df = rdf.copy()
            st.download_button(
                "Export Hasil Prediksi 12 Bulan ke Excel",
                data=export_prediction_excel(export_12_df, title="Prediksi 12 Bulan"),
                file_name=f"Prediksi_12_Bulan_{ds['dataset_name'].replace(' ', '_')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
