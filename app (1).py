import math
from datetime import date, datetime, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# 1. KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="Delivery.AI | Klasifikasi Durasi Pengantaran",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_food_delivery_pipeline.joblib"

# Urutan dan nama fitur mengikuti pipeline final dari Google Colab.
FEATURES = [
    "market_id",
    "store_primary_category",
    "order_protocol",
    "total_items",
    "subtotal",
    "num_distinct_items",
    "min_item_price",
    "max_item_price",
    "total_onshift_partners",
    "total_busy_partners",
    "total_outstanding_orders",
    "order_hour_sin",
    "order_hour_cos",
    "order_day_sin",
    "order_day_cos",
    "is_weekend",
]

CATEGORICAL_FEATURES = [
    "market_id",
    "store_primary_category",
    "order_protocol",
]

CLASS_DESCRIPTIONS = {
    "Cepat": (
        "Pesanan masuk ke kelompok durasi yang relatif lebih singkat "
        "dibandingkan kelompok lain pada data pelatihan."
    ),
    "Sedang": (
        "Pesanan masuk ke kelompok durasi menengah berdasarkan "
        "pembagian kategori pada data pelatihan."
    ),
    "Lambat": (
        "Pesanan masuk ke kelompok durasi yang relatif lebih panjang "
        "dibandingkan kelompok lain pada data pelatihan."
    ),
}


# =========================================================
# 2. TAMPILAN
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #F4F7FB;
    }

    [data-testid="stSidebar"] {
        background: #14243A;
    }

    [data-testid="stSidebar"] * {
        color: #F8FAFC;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding-top: 7px;
        padding-bottom: 7px;
    }
