from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "sipab.db"
MODEL_STORAGE_DIR = BASE_DIR / "models" / "model_storage"
EXPORTS_DIR = BASE_DIR / "exports"

APP_TITLE = "SIPAB — Sistem Informasi Prediksi Harga Bawang Putih"
APP_SHORT_TITLE = "SIPAB"
APP_SUBTITLE = "Sistem Prediksi Harga Bawang Putih Menggunakan Algoritma Random Forest Regression"

# Konfigurasi utama penelitian (tidak diubah pada model utama)
RESEARCH_RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 5,
    "min_samples_split": 2,
    "min_samples_leaf": 2,
    "random_state": 42,
}

# Nilai acuan evaluasi workbook penelitian (dataset awal 2016-2023)
WORKBOOK_EVAL_BENCHMARK = {
    "Random Forest": {
        "mae": 1656.006720631798,
        "rmse": 2219.279577176405,
        "r2": 0.807044039754464,
    },
    "Baseline Naive": {
        "mae": 1303.875,
        "rmse": 1855.725565648111,
        "r2": 0.865084556071362,
    },
}

# Nilai acuan prediksi 2024 workbook penelitian (Rp)
WORKBOOK_2024_BENCHMARK = {
    1: 38325.49804365079,
    2: 39228.61376046175,
    3: 38966.89512842712,
    4: 38672.54996176045,
    5: 36270.35024716949,
    6: 35694.20288617591,
    7: 35667.89090640568,
    8: 35411.09757307234,
    9: 34289.88057726260,
    10: 35015.87357992661,
    11: 35233.59990532344,
    12: 35333.81169753123,
}

BENCHMARK_TOLERANCE = 0.01

DEFAULT_TEST_MONTHS = 24

INDONESIAN_MONTHS = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}

THEME_COLORS = {
    "primary_dark": "#1B4332",
    "primary": "#2D6A4F",
    "secondary": "#52B788",
    "light_green": "#D8F3DC",
    "soft_mint": "#ECFDF5",
    "bg_light": "#F8FAFC",
    "card_bg": "#FFFFFF",
    "border": "#E2E8F0",
    "text_dark": "#1E293B",
    "text_muted": "#64748B",
    "accent_amber": "#D97706",
    "accent_red": "#DC2626",
}

MENU_ITEMS = [
    "Dashboard",
    "Dataset",
    "Preprocessing Data",
    "Training & Testing",
    "Evaluasi Model",
    "Prediksi Harga",
    "Riwayat Prediksi",
    "Pengaturan",
]
