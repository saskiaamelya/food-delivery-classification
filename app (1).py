
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from datetime import date, time, datetime


# =========================================================
# 1. KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="Delivery.AI | Food Delivery Classification",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "best_food_delivery_pipeline.joblib"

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
    "Cepat": {
        "icon": "🚀",
        "description": (
            "Pesanan termasuk kelompok durasi relatif "
            "lebih singkat berdasarkan data pelatihan."
        )
    },
    "Sedang": {
        "icon": "⏱️",
        "description": (
            "Pesanan termasuk kelompok durasi menengah "
            "berdasarkan data pelatihan."
        )
    },
    "Lambat": {
        "icon": "🐢",
        "description": (
            "Pesanan termasuk kelompok durasi relatif "
            "lebih panjang berdasarkan data pelatihan."
        )
    }
}


# =========================================================
# 2. DESAIN APLIKASI
# =========================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F3F6FB;
}

[data-testid="stSidebar"] {
    background-color: #14243A;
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
    font-size: 32px;
    font-weight: 800;
}

.hero p {
    color: #E1EAF4;
    line-height: 1.7;
    font-size: 15px;
}

.hero small {
    color: #B7D6F7;
    font-weight: 800;
    letter-spacing: 2px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px;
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

.result-card {
    background: white;
    border: 1px solid #DCE5EF;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    margin: 15px 0;
}

.result-label {
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    color: #64748B;
}

.result-name {
    font-size: 38px;
    font-weight: 800;
    margin: 12px 0;
    color: #14243A;
}

.result-description {
    color: #475569;
    font-size: 15px;
    line-height: 1.7;
}

.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 11px;
    padding: 30px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. MEMUAT MODEL MACHINE LEARNING
# =========================================================

@st.cache_resource
def load_model(model_path):

    pipeline = joblib.load(model_path)

    if not hasattr(pipeline, "named_steps"):
        raise ValueError(
            "File model bukan pipeline scikit-learn."
        )

    if "preprocessor" not in pipeline.named_steps:
    raise ValueError(
        "Komponen preprocessor tidak ditemukan."
    )

if not hasattr(pipeline, "predict"):
    raise ValueError(
        "Pipeline tidak memiliki fungsi predict."
    )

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

    categorical_imputer = (
        categorical_pipeline.named_steps["imputer"]
    )

    encoder = categorical_pipeline.named_steps["onehot"]

    numeric_defaults = dict(
        zip(
            numeric_columns,
            numeric_imputer.statistics_
        )
    )

    categorical_defaults = dict(
        zip(
            categorical_columns,
            categorical_imputer.statistics_
        )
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
        "sudah berada di repository GitHub."
    )

    st.stop()


try:

    (
        model,
        numeric_defaults,
        categorical_defaults,
        category_options
    ) = load_model(str(MODEL_PATH))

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
        raise ValueError(
            "Pilihan kategori model tidak ditemukan."
        )

except Exception as error:

    st.error("Pipeline model gagal dimuat.")

    st.exception(error)

    st.stop()


# =========================================================
# 4. SESSION STATE
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "navigate_to" not in st.session_state:
    st.session_state.navigate_to = None

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# =========================================================
# 5. NAVIGASI SIDEBAR
# =========================================================

PAGES = [
    "Dashboard",
    "Prediksi",
    "Panduan",
    "Riwayat",
    "Tentang Model"
]

# Mengatur perpindahan halaman sebelum radio dibuat.
# Cara ini menghindari konflik session_state.

if st.session_state.navigate_to in PAGES:

    st.session_state.page = st.session_state.navigate_to

    st.session_state.navigate_to = None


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
        PAGES,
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


# =========================================================
# 6. FUNGSI TAMPILAN HERO
# =========================================================

def show_hero(label, title, description):

    st.markdown(f"""
    <div class="hero">

        <small>{label}</small>

        <h1>{title}</h1>

        <p>{description}</p>

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 7. DASHBOARD
# =========================================================

if page == "Dashboard":

    show_hero(
        "FOOD DELIVERY ANALYTICS",
        "Welcome to Delivery.AI",
        "Sistem klasifikasi durasi pengantaran makanan "
        "menggunakan Machine Learning untuk membantu "
        "mengidentifikasi kategori waktu pengantaran."
    )

    st.markdown("## Ringkasan Sistem")

    st.caption(
        "Informasi mengenai dataset dan model klasifikasi."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Jumlah Data",
        "197.428",
        "Baris dataset"
    )

    col2.metric(
        "Jumlah Fitur",
        "16",
        "Fitur model"
    )

    col3.metric(
        "Jumlah Kategori",
        "3",
        "Cepat, Sedang, Lambat"
    )

    st.markdown("## Performa Model")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Algoritma Terbaik",
        "SVC",
        "Support Vector Classifier"
    )

    col2.metric(
        "CV Macro F1",
        "49,31%",
        "Cross Validation"
    )

    col3.metric(
        "Test Accuracy",
        "48,65%",
        "Data pengujian"
    )

    st.markdown("## Fitur Aplikasi")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info(
            "**Input Pesanan**\n\n"
            "Masukkan karakteristik pesanan makanan."
        )

    with col2:
        st.info(
            "**Klasifikasi Model**\n\n"
            "Data diproses menggunakan pipeline SVC."
        )

    with col3:
        st.info(
            "**Hasil Prediksi**\n\n"
            "Dapatkan kategori Cepat, Sedang, atau Lambat."
        )

    st.warning(
        "Hasil klasifikasi merupakan prediksi berdasarkan "
        "pola data pelatihan, bukan jaminan waktu pengantaran."
    )

    st.markdown("### Siap melakukan klasifikasi?")

    st.write(
        "Pilih menu Prediksi untuk memasukkan informasi pesanan "
        "dan melihat hasil klasifikasi."
    )

    if st.button(
        "🚀 Mulai Prediksi",
        type="primary",
        use_container_width=True
    ):

        st.session_state.navigate_to = "Prediksi"

        st.rerun()


# =========================================================
# 8. HALAMAN PREDIKSI
# =========================================================

elif page == "Prediksi":

    show_hero(
        "PREDICTION CENTER",
        "Prediksi Durasi Pengantaran",
        "Masukkan informasi pesanan untuk mendapatkan "
        "hasil klasifikasi durasi pengantaran makanan."
    )

    st.info(
        "Isi data berdasarkan informasi pesanan dan kondisi "
        "operasional. Gunakan data yang tersedia, bukan perkiraan."
    )

    market_default = categorical_defaults["market_id"]
    store_default = categorical_defaults["store_primary_category"]
    protocol_default = categorical_defaults["order_protocol"]

    if market_default not in market_options:
        market_default = market_options[0]

    if store_default not in store_options:
        store_default = store_options[0]

    if protocol_default not in protocol_options:
        protocol_default = protocol_options[0]

    # -----------------------------------------------------
    # FORM INPUT
    # -----------------------------------------------------

    with st.form("prediction_form"):

        st.markdown("### 01. Informasi Pesanan")

        col1, col2, col3 = st.columns(3)

        with col1:

            market_id = st.selectbox(
                "Market ID",
                market_options,
                index=market_options.index(market_default),
                help="Kode pasar sesuai dataset."
            )

        with col2:

            store_category = st.selectbox(
                "Kategori Toko/Restoran",
                store_options,
                index=store_options.index(store_default),
                format_func=lambda x: str(x).replace(
                    "_", " "
                ).title(),
                help="Kategori utama restoran."
            )

        with col3:

            order_protocol = st.selectbox(
                "Order Protocol",
                protocol_options,
                index=protocol_options.index(protocol_default),
                format_func=lambda x: f"Kode {x}",
                help="Kode metode pemesanan."
            )

        col1, col2, col3 = st.columns(3)

        with col1:

            total_items = st.number_input(
                "Jumlah Seluruh Item",
                min_value=1,
                value=max(
                    1,
                    int(round(get_default(
                        numeric_defaults,
                        "total_items",
                        2
                    )))
                ),
                step=1
            )

        with col2:

            subtotal = st.number_input(
                "Subtotal Pesanan",
                min_value=0.0,
                value=get_default(
                    numeric_defaults,
                    "subtotal",
                    2000
                ),
                step=1.0,
                help="Nilai mengikuti satuan asli dataset."
            )

        with col3:

            distinct_default = min(
                max(
                    1,
                    int(round(get_default(
                        numeric_defaults,
                        "num_distinct_items",
                        2
                    )))
                ),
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
                    numeric_defaults,
                    "min_item_price",
                    500
                ),
                step=1.0
            )

        with col2:

            max_default = max(
                get_default(
                    numeric_defaults,
                    "max_item_price",
                    1500
                ),
                get_default(
                    numeric_defaults,
                    "min_item_price",
                    500
                )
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
                value=max(
                    0,
                    int(round(get_default(
                        numeric_defaults,
                        "total_onshift_partners",
                        10
                    )))
                ),
                step=1
            )

        with col2:

            busy = st.number_input(
                "Mitra Sedang Sibuk",
                min_value=0,
                value=max(
                    0,
                    int(round(get_default(
                        numeric_defaults,
                        "total_busy_partners",
                        5
                    )))
                ),
                step=1
            )

        with col3:

            outstanding = st.number_input(
                "Pesanan Belum Terselesaikan",
                min_value=0,
                value=max(
                    0,
                    int(round(get_default(
                        numeric_defaults,
                        "total_outstanding_orders",
                        10
                    )))
                ),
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
            "akan dihitung otomatis oleh sistem."
        )

        submitted = st.form_submit_button(
            "🔍 KLASIFIKASIKAN DURASI PENGANTARAN",
            type="primary",
            use_container_width=True
        )

    # -----------------------------------------------------
    # PROSES PREDIKSI
    # -----------------------------------------------------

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

        elif busy > onshift:

            st.error(
                "Jumlah mitra yang sedang sibuk tidak boleh "
                "melebihi jumlah mitra yang sedang bertugas."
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

                prediction = str(
                    model.predict(input_df)[0]
                ).strip().title()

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

                st.session_state.history = (
                    st.session_state.history[:100]
                )

            except Exception as error:

                st.error(
                    "Prediksi gagal. Periksa kesesuaian "
                    "input dengan pipeline model."
                )

                st.exception(error)

    # -----------------------------------------------------
    # HASIL KLASIFIKASI
    # HANYA MUNCUL PADA HALAMAN PREDIKSI
    # -----------------------------------------------------

    if st.session_state.last_prediction:

        result = st.session_state.last_prediction

        prediction = result["Hasil Klasifikasi"]

        st.divider()

        st.markdown("## Hasil Klasifikasi")

        st.caption(
            "Hasil berikut diperoleh dari proses klasifikasi "
            "menggunakan model Support Vector Classifier."
        )

        if prediction in CLASS_INFO:

            info = CLASS_INFO[prediction]

            st.markdown(
                f"""
                <div class="result-card">

                    <div class="result-label">
                        HASIL PREDIKSI DELIVERY.AI
                    </div>

                    <div style="font-size:48px;margin-top:15px;">
                        {info["icon"]}
                    </div>

                    <div class="result-name">
                        {prediction.upper()}
                    </div>

                    <div class="result-description">
                        {info["description"]}
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.info(
                f"Hasil klasifikasi model: {prediction}"
            )

        st.markdown("### Ringkasan Informasi Pesanan")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Jumlah Item",
            result["Jumlah Item"]
        )

        col2.metric(
            "Kategori Toko",
            result["Kategori Toko"]
        )

        col3.metric(
            "Kategori Durasi",
            prediction
        )

        with st.expander("Lihat Detail Informasi Pesanan"):

            detail_df = pd.DataFrame({

                "Informasi": list(result.keys()),

                "Nilai": list(result.values())

            })

            st.dataframe(
                detail_df,
                hide_index=True,
                use_container_width=True
            )

        st.warning(
            "Hasil merupakan klasifikasi berdasarkan pola "
            "data pelatihan, bukan estimasi waktu dalam menit "
            "dan bukan jaminan waktu pengantaran aktual."
        )

        if st.button("Bersihkan Hasil Prediksi"):

            st.session_state.last_prediction = None

            st.rerun()


# =========================================================
# 9. HALAMAN PANDUAN
# =========================================================

elif page == "Panduan":

    show_hero(
        "USER GUIDE",
        "Panduan Penggunaan",
        "Pelajari cara menggunakan Delivery.AI "
        "untuk melakukan klasifikasi durasi pengantaran."
    )

    st.markdown("## Cara Menggunakan Aplikasi")

    guide = [

        (
            "01. Buka Menu Prediksi",
            "Pilih menu Prediksi pada bagian navigasi sebelah kiri."
        ),

        (
            "02. Isi Informasi Pesanan",
            "Masukkan Market ID, kategori toko, Order Protocol, "
            "jumlah item, subtotal, dan harga menu."
        ),

        (
            "03. Isi Kondisi Mitra Pengantaran",
            "Masukkan jumlah mitra yang sedang bertugas, "
            "mitra yang sedang sibuk, serta jumlah pesanan "
            "yang belum terselesaikan."
        ),

        (
            "04. Masukkan Waktu Pemesanan",
            "Pilih tanggal dan jam ketika pesanan dibuat. "
            "Sistem akan menghitung fitur waktu secara otomatis."
        ),

        (
            "05. Jalankan Klasifikasi",
            "Klik tombol Klasifikasikan Durasi Pengantaran "
            "untuk memproses data menggunakan model SVC."
        ),

        (
            "06. Baca Hasil Klasifikasi",
            "Sistem akan menampilkan hasil berupa Cepat, "
            "Sedang, atau Lambat."
        ),

        (
            "07. Periksa Riwayat",
            "Buka menu Riwayat untuk melihat hasil klasifikasi "
            "yang telah dilakukan selama sesi aplikasi."
        )
    ]

    for title, description in guide:

        with st.container(border=True):

            st.markdown(f"**{title}**")

            st.write(description)

    st.divider()

    st.markdown("## Penjelasan Variabel Input")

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

        ["Outstanding Orders", "Jumlah pesanan belum selesai."],

        ["Order Hour", "Jam saat pesanan dibuat."],

        ["Order Day", "Hari saat pesanan dibuat."],

        ["Is Weekend", "Penanda apakah pesanan dibuat saat akhir pekan."]

    ], columns=["Variabel", "Penjelasan"])

    st.dataframe(
        glossary,
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Gunakan data operasional atau data yang sesuai "
        "dengan dataset sebagai acuan pengisian. "
        "Hasil klasifikasi tidak menunjukkan estimasi menit."
    )


# =========================================================
# 10. HALAMAN RIWAYAT
# =========================================================

elif page == "Riwayat":

    show_hero(
        "PREDICTION HISTORY",
        "Riwayat Prediksi",
        "Lihat kembali hasil klasifikasi yang pernah dilakukan."
    )

    if st.session_state.history:

        st.markdown("## Ringkasan Aktivitas")

        st.metric(
            "Jumlah Prediksi",
            len(st.session_state.history)
        )

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.markdown("## Daftar Riwayat")

        st.dataframe(
            history_df,
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Riwayat disimpan sementara selama sesi aplikasi "
            "dan dapat hilang ketika sesi aplikasi berakhir."
        )

        st.divider()

        if st.button(
            "🗑️ Hapus Seluruh Riwayat",
            type="secondary"
        ):

            st.session_state.history = []

            st.session_state.last_prediction = None

            st.rerun()

    else:

        st.info(
            "Belum ada riwayat prediksi. "
            "Silakan lakukan klasifikasi terlebih dahulu "
            "melalui menu Prediksi."
        )

        if st.button(
            "Mulai Prediksi",
            type="primary"
        ):

            st.session_state.navigate_to = "Prediksi"

            st.rerun()


# =========================================================
# 11. HALAMAN TENTANG MODEL
# =========================================================

elif page == "Tentang Model":

    show_hero(
        "MODEL INFORMATION",
        "Tentang Model",
        "Informasi mengenai dataset, algoritma, "
        "preprocessing, dan evaluasi model klasifikasi."
    )

    st.markdown("## Informasi Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Jumlah Data Awal",
        "197.428"
    )

    col2.metric(
        "Kolom Dataset",
        "14"
    )

    col3.metric(
        "Fitur Model",
        "16"
    )

    st.divider()

    st.markdown("## Tujuan Penelitian")

    st.write(
        "Penelitian ini bertujuan membangun model Machine "
        "Learning untuk mengklasifikasikan durasi pengantaran "
        "makanan ke dalam tiga kategori, yaitu Cepat, Sedang, "
        "dan Lambat."
    )

    st.markdown("## Pembentukan Target")

    st.write(
        "Durasi pengantaran dihitung berdasarkan selisih "
        "actual_delivery_time dan created_at dalam satuan menit. "
        "Kategori dibentuk berdasarkan kuantil data training."
    )

    st.info(
        "Kategori menunjukkan kelompok relatif dalam dataset, "
        "bukan standar waktu layanan atau SLA resmi."
    )

    st.divider()

    st.markdown("## Algoritma Terbaik")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Algoritma",
        "SVC"
    )

    col2.metric(
        "Kernel",
        "RBF"
    )

    col3.metric(
        "Parameter C",
        "1"
    )

    st.write(
        "Support Vector Classifier merupakan algoritma "
        "klasifikasi yang digunakan untuk membedakan "
        "data ke dalam beberapa kategori."
    )

    st.divider()

    st.markdown("## Evaluasi Model")

    col1, col2 = st.columns(2)

    col1.metric(
        "CV Macro F1",
        "49,31%"
    )

    col2.metric(
        "Test Accuracy",
        "48,65%"
    )

    st.caption(
        "Angka evaluasi merupakan hasil eksperimen di Google Colab, "
        "bukan tingkat keyakinan pada setiap prediksi."
    )

    st.divider()

    st.markdown("## Tahapan Preprocessing")

    preprocessing_steps = [

        "Imputasi data numerik menggunakan median.",

        "Standardisasi fitur numerik.",

        "Imputasi data kategorikal menggunakan modus.",

        "One-Hot Encoding untuk fitur kategorikal.",

        "Feature engineering pada variabel waktu pemesanan.",

        "Klasifikasi menggunakan Support Vector Classifier."
    ]

    for index, step in enumerate(preprocessing_steps, 1):

        st.markdown(f"**{index}.** {step}")

    st.divider()

    st.markdown("## Interpretasi Hasil")

    st.write(
        "Model menghasilkan klasifikasi berdasarkan pola "
        "yang dipelajari dari data pelatihan. Hasil tersebut "
        "digunakan sebagai informasi pendukung untuk "
        "mengidentifikasi kelompok durasi pengantaran."
    )

    st.warning(
        "Nilai Test Accuracy sebesar 48,65% menunjukkan "
        "bahwa performa model pada data pengujian masih "
        "terbatas. Oleh karena itu, hasil klasifikasi "
        "perlu diinterpretasikan secara hati-hati."
    )


# =========================================================
# 12. FOOTER
# =========================================================

st.markdown("""
<div class="footer">

    DELIVERY.AI | FOOD DELIVERY CLASSIFICATION

    <br><br>

    Proyek UAS Big Data dan Machine Learning

</div>
""", unsafe_allow_html=True)
