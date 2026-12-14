from typing import Optional
import streamlit as st

from config import THEME_COLORS
from services.data_service import format_month_id, get_active_dataset


def format_rp(value: Optional[float], decimals: int = 0) -> str:
    if value is None:
        return "-"
    try:
        if decimals == 0:
            s = f"{float(value):,.0f}"
        else:
            s = f"{float(value):,.{decimals}f}"
        # Format pemisah ribuan Indonesia (opsional, gunakan format standar rapi)
        return f"Rp {s}"
    except Exception:
        return "-"


def inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {THEME_COLORS['bg_light']};
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {THEME_COLORS['primary_dark']} 0%, #143326 100%);
            color: #FFFFFF;
        }}
        section[data-testid="stSidebar"] * {{
            color: #FFFFFF;
        }}
        section[data-testid="stSidebar"] .stRadio label {{
            padding: 8px 12px;
            border-radius: 8px;
            margin-bottom: 4px;
            transition: background-color 0.2s ease;
        }}
        section[data-testid="stSidebar"] .stRadio label:hover {{
            background-color: rgba(255, 255, 255, 0.12);
        }}
        .sipab-header {{
            background: linear-gradient(135deg, {THEME_COLORS['primary_dark']} 0%, {THEME_COLORS['primary']} 100%);
            color: #FFFFFF;
            padding: 20px 24px;
            border-radius: 14px;
            margin-bottom: 18px;
            box-shadow: 0 4px 14px rgba(27, 67, 50, 0.14);
        }}
        .sipab-header h1 {{
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: #FFFFFF;
        }}
        .sipab-header p {{
            margin: 6px 0 0 0;
            font-size: 0.92rem;
            color: #D8F3DC;
        }}
        .kpi-card {{
            background-color: #FFFFFF;
            border: 1px solid {THEME_COLORS['border']};
            border-left: 5px solid {THEME_COLORS['primary']};
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
            margin-bottom: 12px;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            color: {THEME_COLORS['text_muted']};
            margin-bottom: 4px;
        }}
        .kpi-value {{
            font-size: 1.28rem;
            font-weight: 700;
            color: {THEME_COLORS['primary_dark']};
            line-height: 1.25;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {THEME_COLORS['text_muted']};
            margin-top: 4px;
        }}
        .section-card {{
            background-color: #FFFFFF;
            border: 1px solid {THEME_COLORS['border']};
            border-radius: 12px;
            padding: 18px;
            margin-bottom: 16px;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        }}
        .status-badge-ok {{
            display: inline-block;
            background-color: {THEME_COLORS['light_green']};
            color: {THEME_COLORS['primary_dark']};
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }}
        .status-badge-warn {{
            display: inline-block;
            background-color: #FEF3C7;
            color: #92400E;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="sipab-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def require_active_dataset():
    ds = get_active_dataset()
    if ds is None or ds["total_rows"] == 0:
        st.warning(
            "Belum ada dataset aktif atau dataset masih kosong. "
            "Silakan buka menu **Dataset** untuk mengunggah file Excel/CSV atau menambahkan data terlebih dahulu."
        )
        return None
    start_lbl = format_month_id(ds["start_period"])
    end_lbl = format_month_id(ds["end_period"])
    st.caption(f"Dataset Aktif: **{ds['dataset_name']}** | Periode: **{start_lbl} – {end_lbl}** | Total Baris: **{ds['total_rows']}**")
    return ds
