import math
from datetime import date, time, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =====================================================
# 1. KONFIGURASI
# =====================================================

st.set_page_config(
    page_title="Delivery.AI | Food Delivery Classification",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path(__file__).parent / "best_food_delivery_pipeline.joblib"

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
    "is_weekend"
]

CLASS_INFO = {
    "Cepat": "Pesanan termasuk kelompok durasi relatif lebih singkat berdasarkan data pelatihan.",
    "Sedang": "Pesanan termasuk kelompok durasi menengah berdasarkan data pelatihan.",
    "Lambat": "Pesanan termasuk kelompok durasi relatif lebih panjang berdasarkan data pelatihan."
}


# =====================================================
# 2. DESAIN APLIKASI
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F3F6FB;
}

[data-testid="stSidebar"] {
    background: #14243A;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #14243A, #285A89);
    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 31px;
    font-weight: 800;
}

.hero p {
    color: #E1EAF4;
    line-height: 1.7;
}

.hero small {
    color: #B7D6F7;
    font-weight: 800;
    letter-spacing: 2px;
}

.result-box {
    background: white;
    border: 1px solid #DCE5EF;
    border-radius: 18px;
    padding: 28px;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 11px;
    padding: 30px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stForm"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 22px;
}

.stButton button,
.stFormSubmitButton button {
    border-radius: 10px;
    font-weight: 700;
    min-height: 43px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MEMUAT MODEL
# =====================================================

@st.cache_resource
def load_model(path):

    pipeline = joblib.load(path)

    if not hasattr(pipeline, "named_steps"):
        raise ValueError("Model bukan pipeline scikit-learn.")

    preprocessor = pipeline.named_steps["preprocessor"]

    transformers = preprocessor.named_transformers_

    numeric_columns = []
    categorical_columns = []

    for name, transformer, columns in preprocessor.transformers_:

        if name == "num":
            numeric_columns = list(columns)

        elif name == "cat":
            categorical_columns = list(columns)

    numeric_pipeline = transformers["num"]
    categorical_pipeline = transformers["cat"]

    numeric_imputer = numeric_pipeline.named_steps["imputer"]
    categorical_imputer = categorical_pipeline.named_steps["imputer"]

    encoder = categorical_pipeline.named_steps["onehot"]

    numeric_defaults = dict(
        zip(numeric_columns, numeric_imputer.statistics_)
    )

    categorical_defaults = dict(
        zip(categorical_columns, categorical_imputer.statistics_)
    )

    category_options = {
        col: list(values)
        for col, values in zip(
            categorical_columns,
            encoder.categories_
        )
    }

    return (
        pipeline,
        numeric_defaults,
        categorical_defaults,
        category_options
    )


def clean_options(values):

    result = []

    for value in values:

        if isinstance(value, np.generic):
            value = value.item()

        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass

        result.append(value)

    return result


def get_default(defaults, key, fallback=0):

    try:
        value = float(defaults.get(key, fallback))

        if not np.isfinite(value):
            return float(fallback)

        return max(0.0, value)

    except (TypeError, ValueError):
        return float(fallback)


if not MODEL_PATH.exists():

    st.error(
        "Model tidak ditemukan. Pastikan file "
        "best_food_delivery_pipeline.joblib "
        "berada di repository GitHub."
    )

    st.stop()


try:

    model, numeric_defaults, categorical_defaults, category_options = (
        load_model(str(MODEL_PATH))
    )

    market_options = clean_options(
        category_options["market_id"]
    )

    store_options = clean_options(
        category_options["store_primary_category"]
    )

    protocol_options = clean_options(
        category_options["order_protocol"]
    )

    if not market_options or not store_options or not protocol_options:
        raise ValueError("Pilihan kategori model tidak ditemukan.")

except Exception as error:

    st.error("Pipeline model gagal dimuat.")

    st.exception(error)

    st.stop()


# =====================================================
# 4. SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# =====================================================
# 5. SIDEBAR NAVIGASI
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="padding:18px 4px;">
        <div style="font-size:40px;">🚚</div>
        <div style="font-size:24px;font-weight:800;">
            Delivery.AI
        </div>
        <div style="font-size:11px;color:#B9C9DA;">
            Food Delivery Classification
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.caption("MAIN MENU")

    page = st.radio(
        "Navigasi",
        [
            "Dashboard",
            "Prediksi",
            "Panduan",
            "Riwayat",
            "Tentang Model"
        ],
        key="page",
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("**MACHINE LEARNING MODEL**")

    st.write("Support Vector Classifier")

    st.caption("Kernel: RBF")
    st.caption("Parameter C: 1")
    st.caption("Kelas: 3 kategori")

    st.divider()

    st.caption("UAS Big Data dan Machine Learning")


# =====================================================
# 6. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <small>FOOD DELIVERY ANALYTICS</small>
        <h1>Welcome to Delivery.AI</h1>
        <p>
        Sistem klasifikasi durasi pengantaran makanan
        menggunakan Machine Learning untuk membantu
        mengidentifikasi kategori waktu pengantaran.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Ringkasan Sistem")

    st.caption(
        "Informasi mengenai dataset dan model klasifikasi."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Jumlah Data",
        "197.428",
        "Baris dataset"
    )

    c2.metric(
        "Jumlah Fitur",
        "16",
        "Fitur model"
    )

    c3.metric(
        "Kategori",
        "3",
        "Cepat, Sedang, Lambat"
    )

    st.markdown("## Fitur Aplikasi")

    a, b, c = st.columns(3)

    a.info(
        "**Input Pesanan**\n\n"
        "Masukkan informasi pesanan dan kondisi operasional."
    )

    b.info(
        "**Klasifikasi Model**\n\n"
        "Data diproses menggunakan pipeline SVC."
    )

    c.info(
        "**Hasil Prediksi**\n\n"
        "Lihat kategori durasi pengantaran makanan."
    )

    st.warning(
        "Hasil klasifikasi merupakan prediksi berdasarkan pola "
        "data pelatihan, bukan jaminan waktu pengantaran."
    )

    if st.button(
        "Mulai Prediksi →",
        type="primary",
        use_container_width=True
    ):

        st.session_state.page = "Prediksi"
        st.rerun()


# =====================================================
# 7. HALAMAN PREDIKSI
# =====================================================

elif page == "Prediksi":

    st.markdown("""
    <div class="hero">
        <small>PREDICTION CENTER</small>
        <h1>Delivery Duration Prediction</h1>
        <p>
        Masukkan informasi pesanan untuk mendapatkan
        hasil klasifikasi durasi pengantaran makanan.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Gunakan data dari catatan operasional atau dataset. "
        "Jangan mengisi variabel operasional berdasarkan tebakan."
    )

    market_default = categorical_defaults["market_id"]
    store_default = categorical_defaults["store_primary_category"]
    protocol_default = categorical_defaults["order_protocol"]

    market_default = market_default if market_default in market_options else market_options[0]
    store_default = store_default if store_default in store_options else store_options[0]
    protocol_default = protocol_default if protocol_default in protocol_options else protocol_options[0]

    with st.form("prediction_form"):

        st.markdown("### 01. Informasi Pesanan")

        col1, col2, col3 = st.columns(3)

        with col1:

            market_id = st.selectbox(
                "Market ID",
                market_options,
                index=market_options.index(market_default),
                format_func=lambda x: f"Market {x}",
                help="Kode pasar sesuai dataset."
            )

        with col2:

            store_category = st.selectbox(
                "Kategori Toko/Restoran",
                store_options,
                index=store_options.index(store_default),
                format_func=lambda x: str(x).replace("_", " ").title(),
                help="Kategori utama restoran."
            )

        with col3:

            order_protocol = st.selectbox(
                "Order Protocol",
                protocol_options,
                index=protocol_options.index(protocol_default),
                format_func=lambda x: f"Kode {x}",
                help="Kode metode pemesanan pada dataset."
            )

        col1, col2, col3 = st.columns(3)

        with col1:

            total_items = st.number_input(
                "Jumlah Seluruh Item",
                min_value=1,
                value=max(1, int(round(get_default(
                    numeric_defaults, "total_items", 2
                )))),
                step=1
            )

        with col2:

            subtotal = st.number_input(
                "Subtotal Pesanan",
                min_value=0.0,
                value=get_default(
                    numeric_defaults, "subtotal", 2000
                ),
                step=1.0,
                help="Nilai mengikuti satuan asli dataset."
            )

        with col3:

            distinct_default = min(
                max(1, int(round(get_default(
                    numeric_defaults, "num_distinct_items", 2
                )))),
                int(total_items)
            )

            num_distinct_items = st.number_input(
                "Jumlah Jenis Menu Berbeda",
                min_value=1,
                max_value=int(total_items),
                value=distinct_default,
                step=1
            )

        col1, col2 = st.columns(2)

        with col1:

            min_item_price = st.number_input(
                "Harga Menu Terendah",
                min_value=0.0,
                value=get_default(
                    numeric_defaults, "min_item_price", 500
                ),
                step=1.0
            )

        with col2:

            max_default = max(
                get_default(numeric_defaults, "max_item_price", 1500),
                get_default(numeric_defaults, "min_item_price", 500)
            )

            max_item_price = st.number_input(
                "Harga Menu Tertinggi",
                min_value=0.0,
                value=max_default,
                step=1.0
            )

        st.divider()

        st.markdown("### 02. Kondisi Mitra Pengantaran")

        col1, col2, col3 = st.columns(3)

        with col1:

            onshift = st.number_input(
                "Mitra Sedang Bertugas",
                min_value=0,
                value=max(0, int(round(get_default(
                    numeric_defaults,
                    "total_onshift_partners", 10
                )))),
                step=1
            )

        with col2:

            busy = st.number_input(
                "Mitra Sedang Sibuk",
                min_value=0,
                value=max(0, int(round(get_default(
                    numeric_defaults,
                    "total_busy_partners", 5
                )))),
                step=1
            )

        with col3:

            outstanding = st.number_input(
                "Pesanan Belum Terselesaikan",
                min_value=0,
                value=max(0, int(round(get_default(
                    numeric_defaults,
                    "total_outstanding_orders", 10
                )))),
                step=1
            )

        st.divider()

        st.markdown("### 03. Waktu Pemesanan")

        col1, col2 = st.columns(2)

        with col1:

            order_date = st.date_input(
                "Tanggal Pesanan Dibuat",
                value=date.today()
            )

        with col2:

            order_time = st.time_input(
                "Jam Pesanan Dibuat",
                value=time(12, 0)
            )

        st.caption(
            "Jam, hari dalam minggu, dan status akhir pekan "
            "akan dihitung otomatis."
        )

        submitted = st.form_submit_button(
            "🔍 KLASIFIKASIKAN DURASI PENGANTARAN",
            type="primary",
            use_container_width=True
        )

    # PROSES PREDIKSI

    if submitted:

        if min_item_price > max_item_price:

            st.error(
                "Harga terendah tidak boleh lebih besar "
                "daripada harga tertinggi."
            )

        elif num_distinct_items > total_items:

            st.error(
                "Jumlah jenis menu berbeda tidak boleh "
                "melebihi jumlah seluruh item."
            )

        else:

            hour = order_time.hour
            day_index = order_date.weekday()

            input_data = {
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
                "order_hour_sin": np.sin(
                    2 * np.pi * hour / 24
                ),
                "order_hour_cos": np.cos(
                    2 * np.pi * hour / 24
                ),
                "order_day_sin": np.sin(
                    2 * np.pi * day_index / 7
                ),
                "order_day_cos": np.cos(
                    2 * np.pi * day_index / 7
                ),
                "is_weekend": int(day_index >= 5)
            }

            input_df = pd.DataFrame(
                [input_data],
                columns=FEATURES
            )

            try:

                prediction = str(model.predict(input_df)[0])

                result = {
                    "Waktu Prediksi": datetime.now().strftime(
                        "%d-%m-%Y %H:%M"
                    ),
                    "Hasil Klasifikasi": prediction,
                    "Kategori Toko": str(store_category),
                    "Jumlah Item": int(total_items),
                    "Tanggal Pesanan": order_date.strftime(
                        "%d-%m-%Y"
                    ),
                    "Jam Pesanan": order_time.strftime("%H:%M")
                }

                st.session_state.last_prediction = result

                st.session_state.history.insert(0, result)

            except Exception as error:

                st.error(
                    "Prediksi gagal. Periksa kesesuaian "
                    "fitur input dengan pipeline model."
                )

                st.exception(error)

    # MENAMPILKAN HASIL

    if st.session_state.last_prediction:

        result = st.session_state.last_prediction

        prediction = result["Hasil Klasifikasi"]

        colors = {
            "Cepat": "#15803D",
            "Sedang": "#B7791F",
            "Lambat": "#B91C1C"
        }

        icons = {
            "Cepat": "🚀",
            "Sedang": "⏱️",
            "Lambat": "🐢"
        }

        color = colors.get(prediction, "#245D9B")

        st.divider()

        st.markdown("## Hasil Klasifikasi")

        st.markdown(f"""
        <div class="result-box">
            <div style="font-size:12px;font-weight:800;
                        letter-spacing:1.5px;color:#64748B;">
                HASIL PREDIKSI DELIVERY.AI
            </div>

            <div style="font-size:48px;margin-top:12px;">
                {icons.get(prediction, "📦")}
            </div>

            <div style="font-size:35px;font-weight:800;
                        color:{color};margin:8px 0;">
                {prediction.upper()}
            </div>

            <div style="color:#475569;line-height:1.7;">
                {CLASS_INFO.get(prediction, "Kategori hasil prediksi model.")}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.warning(
            "Hasil merupakan klasifikasi berdasarkan pola data "
            "pelatihan. Model tidak menghitung estimasi menit dan "
            "tidak menjamin waktu pengantaran aktual."
        )

        with st.expander("Lihat Ringkasan Data"):

            st.dataframe(
                pd.DataFrame({
                    "Informasi": list(result.keys()),
                    "Nilai": list(result.values())
                }),
                hide_index=True,
                use_container_width=True
            )


# =====================================================
# 8. PANDUAN
# =====================================================

elif page == "Panduan":

    st.markdown("""
    <div class="hero">
        <small>USER GUIDE</small>
        <h1>Panduan Penggunaan</h1>
        <p>Petunjuk menggunakan aplikasi Delivery.AI.</p>
    </div>
    """, unsafe_allow_html=True)

    guide = [
        (
            "1. Siapkan Data Pesanan",
            "Siapkan informasi pasar, kategori restoran, "
            "metode pemesanan, dan detail makanan."
        ),
        (
            "2. Isi Informasi Pesanan",
            "Masukkan jumlah item, subtotal, jumlah jenis menu, "
            "serta harga menu terendah dan tertinggi."
        ),
        (
            "3. Isi Kondisi Mitra",
            "Masukkan jumlah mitra yang bertugas, mitra yang sibuk, "
            "dan pesanan yang belum selesai."
        ),
        (
            "4. Pilih Waktu Pesanan",
            "Masukkan tanggal dan jam saat pesanan dibuat."
        ),
        (
            "5. Jalankan Prediksi",
            "Klik tombol klasifikasi untuk memperoleh hasil "
            "kategori Cepat, Sedang, atau Lambat."
        )
    ]

    for title, description in guide:

        with st.container(border=True):

            st.markdown(f"**{title}**")
            st.write(description)

    st.markdown("### Penjelasan Variabel")

    glossary = pd.DataFrame([
        ["Market ID", "Kode pasar pada dataset."],
        ["Store Category", "Kategori utama restoran."],
        ["Order Protocol", "Kode metode pemesanan."],
        ["Total Items", "Jumlah seluruh item makanan."],
        ["Subtotal", "Nilai subtotal sesuai dataset."],
        ["Distinct Items", "Jumlah jenis menu berbeda."],
        ["Minimum Item Price", "Harga menu terendah."],
        ["Maximum Item Price", "Harga menu tertinggi."],
        ["Onshift Partners", "Jumlah mitra yang bertugas."],
        ["Busy Partners", "Jumlah mitra yang sedang sibuk."],
        ["Outstanding Orders", "Jumlah pesanan belum selesai."]
    ], columns=["Variabel", "Penjelasan"])

    st.dataframe(
        glossary,
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Gunakan data operasional atau dataset sebagai acuan "
        "pengisian. Jangan mengisi nilai berdasarkan perkiraan."
    )


# =====================================================
# 9. RIWAYAT
# =====================================================

elif page == "Riwayat":

    st.markdown("""
    <div class="hero">
        <small>PREDICTION HISTORY</small>
        <h1>Riwayat Prediksi</h1>
        <p>Daftar hasil klasifikasi selama sesi aplikasi berlangsung.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.history:

        st.metric(
            "Jumlah Prediksi",
            len(st.session_state.history)
        )

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            hide_index=True,
            use_container_width=True
        )

        if st.button("Hapus Riwayat"):

            st.session_state.history = []
            st.session_state.last_prediction = None

            st.rerun()

        st.caption(
            "Riwayat disimpan sementara selama sesi aplikasi."
        )

    else:

        st.info(
            "Belum ada riwayat prediksi. "
            "Silakan lakukan prediksi terlebih dahulu."
        )


# =====================================================
# 10. TENTANG MODEL
# =====================================================

elif page == "Tentang Model":

    st.markdown("""
    <div class="hero">
        <small>MODEL INFORMATION</small>
        <h1>Tentang Model</h1>
        <p>Informasi dataset dan algoritma klasifikasi.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    c1.metric("Jumlah Data Awal", "197.428")
    c2.metric("Kolom Dataset", "14")
    c3.metric("Fitur Model", "16")

    st.markdown("### Tujuan Penelitian")

    st.write(
        "Membangun model Machine Learning untuk "
        "mengklasifikasikan durasi pengantaran makanan "
        "ke dalam kategori Cepat, Sedang, dan Lambat."
    )

    st.markdown("### Pembentukan Target")

    st.write(
        "Durasi dihitung berdasarkan selisih actual_delivery_time "
        "dan created_at dalam satuan menit. Kategori dibentuk "
        "berdasarkan kuantil data training."
    )

    st.info(
        "Kategori menunjukkan kelompok relatif dalam dataset, "
        "bukan standar waktu layanan atau SLA resmi."
    )

    st.markdown("### Algoritma Terbaik")

    a, b, c = st.columns(3)

    a.metric("Algoritma", "SVC")
    b.metric("Kernel", "RBF")
    c.metric("Parameter C", "1")

    st.markdown("### Evaluasi Model")

    a, b = st.columns(2)

    a.metric("CV Macro F1", "49,31%")
    b.metric("Test Accuracy", "48,65%")

    st.caption(
        "Angka evaluasi merupakan hasil eksperimen di Google Colab, "
        "bukan tingkat keyakinan pada setiap prediksi."
    )

    st.markdown("### Tahapan Preprocessing")

    st.markdown("""
    - Imputasi data numerik menggunakan median.
    - Standardisasi fitur numerik.
    - Imputasi data kategorikal menggunakan modus.
    - One-Hot Encoding.
    - Feature engineering waktu pemesanan.
    - Klasifikasi menggunakan Support Vector Classifier.
    """)

    st.warning(
        "Performa model pada data uji masih terbatas. "
        "Hasil prediksi digunakan sebagai informasi pendukung."
    )


# =====================================================
# 11. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    DELIVERY.AI | FOOD DELIVERY CLASSIFICATION
    <br>
    Proyek UAS Big Data dan Machine Learning
</div>
""", unsafe_allow_html=True)
