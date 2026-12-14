import sys
from pathlib import Path

# Pastikan root folder SIPAB ada di sys.path saat dijalankan via `streamlit run app.py`
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from config import APP_SHORT_TITLE, APP_SUBTITLE, APP_TITLE, MENU_ITEMS
from database import init_db
from pages import (
    dashboard,
    dataset,
    evaluation,
    history,
    prediction,
    preprocessing,
    settings,
    training_testing,
)
from services.data_service import get_active_dataset
from ui_helpers import inject_custom_css


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🧄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    init_db()
    inject_custom_css()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 8px 4px 14px 4px; border-bottom: 1px solid rgba(255,255,255,0.18); margin-bottom: 14px;">
                <div style="font-size: 1.35rem; font-weight: 800; letter-spacing: 0.04em;">🧄 {APP_SHORT_TITLE}</div>
                <div style="font-size: 0.78rem; color: #D8F3DC; margin-top: 4px; line-height: 1.35;">
                    {APP_SUBTITLE}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        menu_icons = {
            "Dashboard": "📊 Dashboard",
            "Dataset": "🗂️ Dataset",
            "Preprocessing Data": "⚙️ Preprocessing Data",
            "Training & Testing": "🌲 Training & Testing",
            "Evaluasi Model": "📈 Evaluasi Model",
            "Prediksi Harga": "🔮 Prediksi Harga",
            "Riwayat Prediksi": "🕘 Riwayat Prediksi",
            "Pengaturan": "🛠️ Pengaturan",
        }

        selected = st.radio(
            "Navigasi Utama",
            MENU_ITEMS,
            format_func=lambda item: menu_icons.get(item, item),
            label_visibility="collapsed",
        )

        st.markdown("---")
        active_ds = get_active_dataset()
        if active_ds:
            st.markdown(
                f"""
                <div style="background: rgba(255,255,255,0.10); padding: 10px 12px; border-radius: 10px; font-size: 0.80rem;">
                    <div style="color: #D8F3DC; font-weight: 600;">Dataset Aktif</div>
                    <div style="font-weight: 700; margin-top: 2px;">{active_ds['dataset_name']}</div>
                    <div style="color: #D8F3DC; margin-top: 2px;">{active_ds['total_rows']} baris data</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.caption("Belum ada dataset aktif.")

    page_map = {
        "Dashboard": dashboard.render,
        "Dataset": dataset.render,
        "Preprocessing Data": preprocessing.render,
        "Training & Testing": training_testing.render,
        "Evaluasi Model": evaluation.render,
        "Prediksi Harga": prediction.render,
        "Riwayat Prediksi": history.render,
        "Pengaturan": settings.render,
    }
    page_map[selected]()


if __name__ == "__main__":
    main()
