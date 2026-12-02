
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from datetime import date, time

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Food Delivery Classification",
    page_icon="🚚",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "best_food_delivery_pipeline.joblib"


# ==========================================
# 2. MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    preprocessor = model.named_steps["preprocessor"]

    categorical_pipeline = (
        preprocessor.named_transformers_["cat"]
    )

    encoder = categorical_pipeline.named_steps["onehot"]

    category_names = [
        "market_id",
        "store_primary_category",
        "order_protocol"
    ]

    categories = {}

    for name, values in zip(category_names, encoder.categories_):

        categories[name] = [
            value.item() if isinstance(value, np.generic) else value
            for value in values
            if not pd.isna(value)
        ]

    numeric_pipeline = (
        preprocessor.named_transformers_["num"]
    )

    numeric_names = [
        "total_items",
        "subtotal",
        "num_distinct_items",
        "min_item_price",
        "max_item_price",
        "total_onshift_partners",
        "total_busy_partners",
        "total_outstanding_orders"
    ]

    medians = dict(
        zip(
            numeric_names,
            numeric_pipeline.named_steps["imputer"].statistics_
        )
    )

    return model, categories, medians


try:
    model, categories, medians = load_model()

except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()


def default_value(name, fallback=1.0):

    value = medians.get(name, fallback)

    if pd.isna(value):
        return float(fallback)

    return max(0.0, float(value))


# ==========================================
# 3. HEADER
# ==========================================

st.title("🚚 Food Delivery Classification")

st.markdown(
    "### Sistem Klasifikasi Durasi Pengantaran Makanan"
)

st.write(
    "Aplikasi ini menggunakan algoritma Support Vector "
    "Classifier (SVC) untuk mengklasifikasikan durasi "
    "pengantaran makanan ke dalam kategori Cepat, "
    "Sedang, dan Lambat."
)

st.divider()


# ==========================================
# 4. FORM INPUT
# ==========================================

st.subheader("📋 Input Karakteristik Pesanan")

st.info(
    "Masukkan karakteristik pesanan sesuai dengan "
    "data yang digunakan dalam penelitian."
)

with st.form("prediction_form"):

    st.markdown("#### A. Informasi Pesanan")

    col1, col2, col3 = st.columns(3)

    with col1:

        market_id = st.selectbox(
            "Market ID",
            categories["market_id"]
        )

        total_items = st.number_input(
            "Total Items",
            min_value=0.0,
            value=default_value("total_items", 2),
            step=1.0
        )

    with col2:

        store_category = st.selectbox(
            "Kategori Utama Toko",
            categories["store_primary_category"]
        )

        subtotal = st.number_input(
            "Subtotal",
            min_value=0.0,
            value=default_value("subtotal", 2000)
        )

    with col3:

        order_protocol = st.selectbox(
            "Order Protocol",
            categories["order_protocol"]
        )

        num_distinct_items = st.number_input(
            "Jumlah Item Berbeda",
            min_value=0.0,
            value=min(
                default_value("num_distinct_items", 2),
                default_value("total_items", 2)
            ),
            step=1.0
        )

    col4, col5 = st.columns(2)

    with col4:

        min_item_price = st.number_input(
            "Harga Item Minimum",
            min_value=0.0,
            value=default_value("min_item_price", 500)
        )

    with col5:

        max_item_price = st.number_input(
            "Harga Item Maksimum",
            min_value=0.0,
            value=max(
                default_value("max_item_price", 1500),
                default_value("min_item_price", 500)
            )
        )

    st.divider()

    st.markdown("#### B. Informasi Mitra Pengantaran")

    col6, col7, col8 = st.columns(3)

    with col6:

        onshift = st.number_input(
            "Mitra Sedang Bertugas",
            min_value=0.0,
            value=default_value("total_onshift_partners", 10)
        )

    with col7:

        busy = st.number_input(
            "Mitra Sedang Sibuk",
            min_value=0.0,
            value=default_value("total_busy_partners", 5)
        )

    with col8:

        outstanding = st.number_input(
            "Pesanan Belum Selesai",
            min_value=0.0,
            value=default_value("total_outstanding_orders", 10)
        )

    st.divider()

    st.markdown("#### C. Waktu Pemesanan")

    col9, col10 = st.columns(2)

    with col9:

        order_date = st.date_input(
            "Tanggal Pemesanan",
            value=date.today()
        )

    with col10:

        order_time = st.time_input(
            "Jam Pemesanan",
            value=time(12, 0)
        )

    submit = st.form_submit_button(
        "🔍 PREDIKSI DURASI PENGANTARAN",
        use_container_width=True
    )


# ==========================================
# 5. PROSES PREDIKSI
# ==========================================

if submit:

    if total_items < num_distinct_items:

        st.error(
            "Jumlah item berbeda tidak boleh melebihi total item."
        )

    elif min_item_price > max_item_price:

        st.error(
            "Harga minimum tidak boleh melebihi harga maksimum."
        )

    else:

        hour = order_time.hour
        day = order_date.weekday()

        order_hour_sin = np.sin(2 * np.pi * hour / 24)
        order_hour_cos = np.cos(2 * np.pi * hour / 24)

        order_day_sin = np.sin(2 * np.pi * day / 7)
        order_day_cos = np.cos(2 * np.pi * day / 7)

        is_weekend = int(day >= 5)

        feature_columns = [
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
            "is_weekend"
        ]

        input_data = pd.DataFrame([{

            "market_id": market_id,
            "store_primary_category": store_category,
            "order_protocol": order_protocol,
            "total_items": total_items,
            "subtotal": subtotal,
            "num_distinct_items": num_distinct_items,
            "min_item_price": min_item_price,
            "max_item_price": max_item_price,
            "total_onshift_partners": onshift,
            "total_busy_partners": busy,
            "total_outstanding_orders": outstanding,
            "order_hour_sin": order_hour_sin,
            "order_hour_cos": order_hour_cos,
            "order_day_sin": order_day_sin,
            "order_day_cos": order_day_cos,
            "is_weekend": is_weekend

        }], columns=feature_columns)

        try:

            prediction = model.predict(input_data)[0]

            st.divider()
            st.subheader("📊 Hasil Klasifikasi")

            if prediction == "Cepat":

                st.success(
                    "🚀 Kategori Durasi Pengantaran: CEPAT"
                )

            elif prediction == "Sedang":

                st.warning(
                    "⏳ Kategori Durasi Pengantaran: SEDANG"
                )

            else:

                st.error(
                    "🐢 Kategori Durasi Pengantaran: LAMBAT"
                )

            st.markdown(
                f"## Hasil Prediksi: {prediction}"
            )

            st.caption(
                "Hasil merupakan kategori klasifikasi model, "
                "bukan estimasi waktu pengantaran dalam menit."
            )

            with st.expander("Lihat data input"):

                st.dataframe(
                    input_data,
                    use_container_width=True
                )

        except Exception as e:

            st.error(f"Terjadi kesalahan saat prediksi: {e}")


# ==========================================
# 6. INFORMASI MODEL
# ==========================================

st.divider()

st.subheader("Informasi Model Machine Learning")

col_a, col_b, col_c = st.columns(3)

col_a.metric("Algoritma", "SVC")
col_b.metric("Kernel", "RBF")
col_c.metric("Parameter C", "1")

st.caption(
    "Food Delivery Classification | Machine Learning Project"
)
