# SIPAB — Sistem Informasi Prediksi Harga Bawang Putih

Aplikasi web penelitian berbasis Python + Streamlit + SQLite untuk memprediksi harga bawang putih menggunakan **Random Forest Regression** dan membandingkan performanya dengan **Baseline Naive**.

## Struktur Proyek

```text
SIPAB/
├── .streamlit/config.toml
├── app.py
├── config.py
├── database.py
├── ui_helpers.py
├── pages/
│   ├── dashboard.py
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── training_testing.py
│   ├── evaluation.py
│   ├── prediction.py
│   ├── history.py
│   └── settings.py
├── services/
│   ├── data_service.py
│   ├── preprocessing_service.py
│   ├── random_forest_service.py
│   ├── evaluation_service.py
│   ├── prediction_service.py
│   └── export_service.py
├── models/model_storage/
├── database/sipab.db
├── exports/
├── tests/test_model.py
├── requirements.txt
└── README.md
```

## Instalasi

```bash
cd SIPAB
py -m pip install -r requirements.txt
```

## Menjalankan Aplikasi

```bash
cd SIPAB
py -m streamlit run app.py
```

## Menjalankan Pengujian Otomatis

```bash
cd SIPAB
py -m unittest tests/test_model.py -v
```
