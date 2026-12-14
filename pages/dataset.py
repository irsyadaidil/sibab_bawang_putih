from pathlib import Path
import pandas as pd
import streamlit as st

from services.data_service import (
    add_single_row,
    append_rows_to_dataset,
    create_dataset_with_rows,
    create_empty_dataset,
    delete_dataset,
    delete_rows,
    format_month_id,
    get_active_dataset,
    get_dataset_rows,
    get_excel_sheet_names,
    inspect_uploaded_file,
    list_datasets,
    set_active_dataset,
    update_single_row,
    validate_and_normalize_dataframe,
)
from services.export_service import export_dataset_excel, generate_dataset_template_excel
from ui_helpers import format_rp, render_page_header


def render() -> None:
    render_page_header(
        "Manajemen Dataset (CRUD)",
        "Kelola dataset penelitian, import file Excel/CSV dengan pemetaan kolom, validasi data, serta operasi tambah, ubah, dan hapus",
    )

    datasets = list_datasets()
    active_ds = get_active_dataset()

    # Bagian 1: Pengelola Dataset Tersimpan & Tombol Aksi Utama
    with st.container():
        st.subheader("1. Pemilihan & Pengelolaan Dataset Aktif")
        col_sel, col_btn1, col_btn2, col_btn3 = st.columns([3, 1.3, 1.3, 1.4])

        with col_sel:
            if datasets:
                ds_options = {
                    f"[{d['id']}] {d['dataset_name']} ({d['total_rows']} baris | {format_month_id(d['start_period'])} – {format_month_id(d['end_period'])})": d["id"]
                    for d in datasets
                }
                active_idx = 0
                if active_ds:
                    for i, d in enumerate(datasets):
                        if d["id"] == active_ds["id"]:
                            active_idx = i
                            break
                selected_label = st.selectbox(
                    "Pilih Dataset Tersimpan",
                    list(ds_options.keys()),
                    index=active_idx,
                )
                selected_ds_id = ds_options[selected_label]
            else:
                selected_ds_id = None
                st.info("Belum ada dataset tersimpan.")

        with col_btn1:
            st.write("")
            if selected_ds_id and active_ds and selected_ds_id != active_ds["id"]:
                if st.button("Aktifkan Dataset", use_container_width=True, type="primary"):
                    set_active_dataset(selected_ds_id)
                    st.success("Dataset aktif berhasil diganti.")
                    st.rerun()
            elif active_ds:
                st.button("Dataset Aktif", disabled=True, use_container_width=True)

        with col_btn2:
            st.write("")
            st.download_button(
                "Download Template Dataset",
                data=generate_dataset_template_excel(),
                file_name="Template_Dataset_SIPAB.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

        with col_btn3:
            st.write("")
            if active_ds and active_ds["total_rows"] > 0:
                export_df = get_dataset_rows(active_ds["id"])
                st.download_button(
                    "Export Excel",
                    data=export_dataset_excel(export_df),
                    file_name=f"Dataset_{active_ds['dataset_name'].replace(' ', '_')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

    # Hapus dataset tersimpan / buat dataset kosong
    with st.expander("Opsi Tambahan Dataset (Buat Dataset Kosong / Hapus Dataset)", expanded=False):
        c_new, c_del = st.columns(2)
        with c_new:
            new_empty_name = st.text_input("Nama Dataset Manual Baru", placeholder="Misal: Dataset Bawang Putih 2025")
            if st.button("Buat Dataset Kosong Baru"):
                if not new_empty_name.strip():
                    st.error("Nama dataset tidak boleh kosong.")
                else:
                    create_empty_dataset(new_empty_name.strip())
                    st.success(f"Dataset '{new_empty_name.strip()}' berhasil dibuat dan diaktifkan.")
                    st.rerun()
        with c_del:
            if active_ds:
                st.warning(f"Menghapus dataset **{active_ds['dataset_name']}** akan menghapus seluruh baris data, preprocessing, dan hasil model terkait.")
                confirm_del_ds = st.checkbox("Saya yakin ingin menghapus dataset aktif ini.", key="confirm_del_ds")
                if st.button("Hapus Dataset Aktif", disabled=not confirm_del_ds):
                    delete_dataset(active_ds["id"])
                    st.success("Dataset berhasil dihapus.")
                    st.rerun()

    st.markdown("---")

    # Bagian 2: Import Excel / CSV dengan Deteksi Kolom Ambigu (Kolom C vs F) & Validasi
    with st.expander("Import Excel / CSV (Unggah Dataset Baru atau Tambahkan Data)", expanded=(active_ds is None)):
        uploaded_file = st.file_uploader("Unggah file Excel (.xlsx) atau CSV (.csv)", type=["xlsx", "csv"])
        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            ext = Path(uploaded_file.name).suffix.lower()

            chosen_sheet = None
            if ext in (".xlsx", ".xlsm", ".xls"):
                sheets = get_excel_sheet_names(file_bytes)
                default_sheet_idx = sheets.index("Dataset Asli") if "Dataset Asli" in sheets else 0
                chosen_sheet = st.selectbox("Pilih Sheet Excel", sheets, index=default_sheet_idx)

            try:
                inspection = inspect_uploaded_file(file_bytes, uploaded_file.name, sheet_name=chosen_sheet)
            except Exception as e:
                st.error(f"Gagal membaca file: {e}")
                inspection = None

            if inspection is not None:
                if inspection.missing_required:
                    st.error(
                        "Peringatan: Kolom wajib berikut belum terdeteksi otomatis: "
                        + ", ".join(inspection.missing_required)
                        + ". Silakan periksa pemetaan kolom di bawah."
                    )

                if inspection.is_garlic_ambiguous:
                    st.warning(
                        "⚠️ **Terdeteksi lebih dari satu kolom Harga Bawang Putih (Garlic Price)!**\n\n"
                        "Sesuai workbook penelitian, terdapat dua kolom `Garlic Price (Rp)` yaitu **Kolom C** dan **Kolom F**, "
                        "dan **Kolom F** digunakan sebagai sumber harga bawang putih untuk input X1 dan target Y. "
                        "Silakan konfirmasi pemetaan kolom di bawah ini."
                    )

                col_options = {f"Kolom {c.letter} — {c.header} (contoh: {c.sample_values[:2]})": c.index for c in inspection.columns}
                col_labels = list(col_options.keys())
                opt_none_labels = ["— Tidak Ada / Lewati —"] + col_labels

                def _idx_to_opt(col_idx, allow_none=False):
                    if col_idx is None:
                        return 0
                    for i, c in enumerate(inspection.columns):
                        if c.index == col_idx:
                            return i + 1 if allow_none else i
                    return 0

                st.markdown("#### Konfirmasi Pemetaan Kolom")
                mc1, mc2 = st.columns(2)
                with mc1:
                    m_month = col_options[st.selectbox("Kolom Month (Tanggal/Bulan)*", col_labels, index=_idx_to_opt(inspection.suggested_mapping["month"]))]
                    m_garlic_used = col_options[
                        st.selectbox(
                            "Kolom Garlic Price (Rp) YANG DIGUNAKAN (X1 & Y)*",
                            col_labels,
                            index=_idx_to_opt(inspection.suggested_mapping["garlic_price_used"]),
                            help="Untuk workbook penelitian, pilih Kolom F.",
                        )
                    ]
                    m_rainfall = col_options[st.selectbox("Kolom Rainfall (mm)*", col_labels, index=_idx_to_opt(inspection.suggested_mapping["rainfall"]))]
                    m_rainy = col_options[st.selectbox("Kolom Number of Rainy Days*", col_labels, index=_idx_to_opt(inspection.suggested_mapping["rainy_days"]))]
                with mc2:
                    m_inflation = col_options[st.selectbox("Kolom Inflation*", col_labels, index=_idx_to_opt(inspection.suggested_mapping["inflation"]))]
                    sel_src = st.selectbox("Kolom Garlic Price Pembanding (Kolom C, Opsional)", opt_none_labels, index=_idx_to_opt(inspection.suggested_mapping["garlic_price_source"], allow_none=True))
                    m_garlic_src = None if sel_src == "— Tidak Ada / Lewati —" else col_options[sel_src]
                    sel_chili = st.selectbox("Kolom Red Chili Price (Opsional)", opt_none_labels, index=_idx_to_opt(inspection.suggested_mapping["red_chili_price"], allow_none=True))
                    m_chili = None if sel_chili == "— Tidak Ada / Lewati —" else col_options[sel_chili]
                    sel_shallot = st.selectbox("Kolom Shallot Price (Opsional)", opt_none_labels, index=_idx_to_opt(inspection.suggested_mapping["shallot_price"], allow_none=True))
                    m_shallot = None if sel_shallot == "— Tidak Ada / Lewati —" else col_options[sel_shallot]

                col_mapping = {
                    "month": m_month,
                    "rainfall": m_rainfall,
                    "garlic_price_used": m_garlic_used,
                    "garlic_price_source": m_garlic_src,
                    "red_chili_price": m_chili,
                    "shallot_price": m_shallot,
                    "rainy_days": m_rainy,
                    "inflation": m_inflation,
                }

                validation = validate_and_normalize_dataframe(inspection.raw_df, col_mapping)

                if not validation.is_valid:
                    st.error("Validasi dataset gagal. Harap perbaiki masalah berikut pada file sumber:")
                    for err in validation.errors:
                        st.markdown(f"- ❌ {err}")
                else:
                    st.success(
                        f"Validasi lolos: **{validation.total_rows} baris** siap disimpan "
                        f"(Periode: **{format_month_id(validation.start_period)} – {format_month_id(validation.end_period)}**)."
                    )
                    for w in validation.warnings:
                        st.warning(f"⚠️ {w}")

                    st.dataframe(validation.clean_df.head(10), use_container_width=True, hide_index=True)

                    import_mode = st.radio(
                        "Mode Penyimpanan Dataset",
                        [
                            "Simpan sebagai Dataset Baru (Aktifkan)",
                            "Tambahkan ke Dataset Aktif Saat Ini",
                        ],
                        horizontal=True,
                    )

                    if import_mode == "Simpan sebagai Dataset Baru (Aktifkan)":
                        default_name = Path(uploaded_file.name).stem
                        ds_name_input = st.text_input("Nama Dataset Baru", value=default_name)
                        if st.button("Simpan & Aktifkan Dataset", type="primary"):
                            if not ds_name_input.strip():
                                st.error("Nama dataset wajib diisi.")
                            else:
                                create_dataset_with_rows(ds_name_input.strip(), validation.clean_df, activate=True)
                                st.success(f"Dataset '{ds_name_input.strip()}' berhasil disimpan dan diaktifkan!")
                                st.rerun()
                    else:
                        if active_ds is None:
                            st.info("Belum ada dataset aktif. Pilih mode 'Simpan sebagai Dataset Baru'.")
                        else:
                            overwrite_dup = st.checkbox("Timpa data jika ada bulan yang sama pada dataset aktif", value=False)
                            if st.button("Tambahkan ke Dataset Aktif", type="primary"):
                                try:
                                    ins, upd = append_rows_to_dataset(active_ds["id"], validation.clean_df, overwrite_duplicates=overwrite_dup)
                                    st.success(f"Berhasil menambahkan {ins} baris baru dan memperbarui {upd} baris. Data telah diurutkan ulang secara kronologis.")
                                    st.rerun()
                                except ValueError as ve:
                                    st.error(str(ve))

    if active_ds is None:
        return

    st.markdown("---")
    st.subheader(f"2. Data Tabel — {active_ds['dataset_name']}")

    raw_all = get_dataset_rows(active_ds["id"])
    years = sorted(list({str(m)[:4] for m in raw_all["month"].tolist()})) if not raw_all.empty else []

    f1, f2, f3 = st.columns([2.5, 1.5, 1])
    with f1:
        search_q = st.text_input("Cari Data (bulan, tahun, atau harga)", placeholder="Contoh: 2023 atau Januari")
    with f2:
        year_opt = st.selectbox("Filter Tahun", ["Semua Tahun"] + years)
        year_val = int(year_opt) if year_opt != "Semua Tahun" else None
    with f3:
        page_size = st.selectbox("Baris / Halaman", [12, 24, 48, 96, 200], index=1)

    filtered_df = get_dataset_rows(active_ds["id"], search=search_q, year_filter=year_val)

    total_items = len(filtered_df)
    total_pages = max(1, (total_items + page_size - 1) // page_size)
    page_num = st.number_input("Halaman", min_value=1, max_value=total_pages, value=1, step=1) if total_pages > 1 else 1
    start_idx = (page_num - 1) * page_size
    end_idx = start_idx + page_size
    page_df = filtered_df.iloc[start_idx:end_idx].copy()

    st.caption(f"Menampilkan {len(page_df)} dari {total_items} baris (Halaman {page_num}/{total_pages}).")

    if not page_df.empty:
        disp_df = page_df[
            [
                "id",
                "month",
                "month_label",
                "garlic_price_used",
                "rainfall",
                "rainy_days",
                "inflation",
                "garlic_price_source",
                "red_chili_price",
                "shallot_price",
            ]
        ].rename(
            columns={
                "id": "ID",
                "month": "Tanggal",
                "month_label": "Bulan & Tahun",
                "garlic_price_used": "Garlic Price Digunakan (F)",
                "rainfall": "Rainfall (mm)",
                "rainy_days": "Hari Hujan",
                "inflation": "Inflasi",
                "garlic_price_source": "Garlic Price Pembanding (C)",
                "red_chili_price": "Red Chili Price",
                "shallot_price": "Shallot Price",
            }
        )
        st.dataframe(disp_df, use_container_width=True, hide_index=True)
    else:
        st.info("Tidak ada data yang cocok dengan filter pencarian.")

    # Bagian 3: CRUD Manual (Tambah Data, Edit Data, Hapus Data)
    tab_add, tab_edit, tab_del = st.tabs(["➕ Tambah Data", "✏️ Edit Data", "🗑️ Hapus Data"])

    with tab_add:
        with st.form("form_add_row"):
            ac1, ac2, ac3 = st.columns(3)
            with ac1:
                add_month = st.text_input("Bulan / Tanggal (YYYY-MM-DD)*", placeholder="2024-01-01")
                add_price = st.number_input("Harga Bawang Putih Digunakan (Rp)*", min_value=0.0, value=35000.0, step=100.0)
            with ac2:
                add_rain = st.number_input("Curah Hujan / Rainfall (mm)*", min_value=0.0, value=200.0, step=1.0)
                add_days = st.number_input("Jumlah Hari Hujan*", min_value=0.0, max_value=31.0, value=15.0, step=1.0)
            with ac3:
                add_inf = st.number_input("Inflasi (%)*", value=1.50, step=0.01, format="%.4f")
                add_price_src = st.number_input("Garlic Price Pembanding (Opsional)", min_value=0.0, value=0.0, step=100.0)
            submitted_add = st.form_submit_button("Tambah Data", type="primary")
            if submitted_add:
                try:
                    add_single_row(
                        active_ds["id"],
                        {
                            "month": add_month,
                            "garlic_price_used": add_price,
                            "rainfall": add_rain,
                            "rainy_days": add_days,
                            "inflation": add_inf,
                            "garlic_price_source": add_price_src if add_price_src > 0 else None,
                        },
                    )
                    st.success("Data baru berhasil ditambahkan dan diurutkan. Preprocessing & model lama ditandai perlu dihitung ulang.")
                    st.rerun()
                except ValueError as ve:
                    st.error(str(ve))

    with tab_edit:
        if raw_all.empty:
            st.info("Belum ada data untuk diubah.")
        else:
            row_map = {f"[{r['id']}] {r['month_label']} — {format_rp(r['garlic_price_used'])}": r for _, r in raw_all.iterrows()}
            chosen_row_lbl = st.selectbox("Pilih Baris yang Akan Diedit", list(row_map.keys()))
            target_r = row_map[chosen_row_lbl]
            with st.form("form_edit_row"):
                ec1, ec2, ec3 = st.columns(3)
                with ec1:
                    ed_month = st.text_input("Tanggal / Bulan (YYYY-MM-DD)*", value=str(target_r["month"]))
                    ed_price = st.number_input("Harga Bawang Putih (Rp)*", min_value=0.0, value=float(target_r["garlic_price_used"]), step=100.0)
                with ec2:
                    ed_rain = st.number_input("Curah Hujan (mm)*", min_value=0.0, value=float(target_r["rainfall"]), step=1.0)
                    ed_days = st.number_input("Jumlah Hari Hujan*", min_value=0.0, max_value=31.0, value=float(target_r["rainy_days"]), step=1.0)
                with ec3:
                    ed_inf = st.number_input("Inflasi (%)*", value=float(target_r["inflation"]), step=0.01, format="%.4f")
                    src_val = float(target_r["garlic_price_source"]) if pd.notna(target_r["garlic_price_source"]) else 0.0
                    ed_src = st.number_input("Garlic Price Pembanding (Opsional)", min_value=0.0, value=src_val, step=100.0)

                submitted_edit = st.form_submit_button("Simpan Perubahan", type="primary")
                if submitted_edit:
                    try:
                        update_single_row(
                            int(target_r["id"]),
                            {
                                "month": ed_month,
                                "garlic_price_used": ed_price,
                                "rainfall": ed_rain,
                                "rainy_days": ed_days,
                                "inflation": ed_inf,
                                "garlic_price_source": ed_src if ed_src > 0 else None,
                                "red_chili_price": target_r["red_chili_price"],
                                "shallot_price": target_r["shallot_price"],
                            },
                        )
                        st.success("Perubahan data berhasil disimpan.")
                        st.rerun()
                    except ValueError as ve:
                        st.error(str(ve))

    with tab_del:
        if raw_all.empty:
            st.info("Belum ada data untuk dihapus.")
        else:
            del_options = {f"[{r['id']}] {r['month_label']} ({format_rp(r['garlic_price_used'])})": int(r["id"]) for _, r in raw_all.iterrows()}
            selected_del_labels = st.multiselect("Pilih Satu atau Beberapa Data untuk Dihapus", list(del_options.keys()))
            if selected_del_labels:
                st.warning(f"Anda akan menghapus **{len(selected_del_labels)}** baris data secara permanen.")
                confirm_del_rows = st.checkbox("Konfirmasi penghapusan data terpilih.", key="confirm_del_rows")
                if st.button("Hapus Data Terpilih", type="primary", disabled=not confirm_del_rows):
                    ids_to_del = [del_options[lbl] for lbl in selected_del_labels]
                    deleted_cnt = delete_rows(active_ds["id"], ids_to_del)
                    st.success(f"{deleted_cnt} baris data berhasil dihapus.")
                    st.rerun()
