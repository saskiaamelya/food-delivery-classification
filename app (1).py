import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from datetime import date, time, datetime

# =========================================================
# 1. KONFIGURASI
# =========================================================
st.set_page_config(
    page_title="Delivery.AI | Klasifikasi Durasi Pengantaran",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>

/* Memperlebar area utama aplikasi */
[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 100% !important;
    width: 100% !important;
    padding-left: 3rem !important;
    padding-right: 3rem !important;
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
}

/* Memastikan area utama menggunakan lebar layar */
[data-testid="stAppViewContainer"] .main {
    width: 100% !important;
}

/* Tampilan lebih nyaman di layar kecil */
@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"],
    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
}

</style>
""", unsafe_allow_html=True)

MODEL_PATH = Path(__file__).parent / "best_food_delivery_pipeline.joblib"

FEATURES = [
    "market_id", "store_primary_category", "order_protocol",
    "total_items", "subtotal", "num_distinct_items",
    "min_item_price", "max_item_price",
    "total_onshift_partners", "total_busy_partners",
    "total_outstanding_orders", "order_hour_sin",
    "order_hour_cos", "order_day_sin", "order_day_cos",
    "is_weekend"
]

PAGES = ["Dashboard", "Prediksi", "Panduan", "Riwayat", "Tentang Model"]

CLASS_INFO = {
    "Cepat": ("🚀", "Pesanan termasuk kelompok durasi relatif lebih singkat berdasarkan data pelatihan."),
    "Sedang": ("⏱️", "Pesanan termasuk kelompok durasi menengah berdasarkan data pelatihan."),
    "Lambat": ("🐢", "Pesanan termasuk kelompok durasi relatif lebih panjang berdasarkan data pelatihan.")
}

# =========================================================
# 2. TAMPILAN
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'Inter',sans-serif;}
.stApp {background:#F3F6FB;}
[data-testid="stSidebar"] {background:#14243A;}
[data-testid="stSidebar"] * {color:#FFFFFF;}
.block-container {max-width:1250px;padding-top:2rem;padding-bottom:3rem;}
.hero {background:linear-gradient(120deg,#14243A,#285A89);padding:32px;border-radius:20px;color:white;margin-bottom:24px;}
.hero h1 {color:white;font-size:31px;font-weight:800;margin-top:10px;}
.hero p {color:#E1EAF4;line-height:1.7;}
.hero small {color:#B7D6F7;font-weight:800;letter-spacing:2px;}
div[data-testid="stMetric"] {background:white;border:1px solid #E2E8F0;border-radius:14px;padding:16px;}
div[data-testid="stForm"] {background:white;border:1px solid #E2E8F0;border-radius:16px;padding:20px;}
.stButton button,.stFormSubmitButton button {border-radius:10px;font-weight:700;min-height:42px;}
.result-card {background:white;border:1px solid #DCE5EF;border-radius:18px;padding:28px;text-align:center;margin:16px 0;}
.result-label {font-size:13px;font-weight:700;letter-spacing:2px;color:#64748B;}
.result-name {font-size:38px;font-weight:800;margin:12px 0;color:#14243A;}
.result-description {color:#475569;font-size:15px;line-height:1.7;}
.footer {text-align:center;color:#94A3B8;font-size:11px;padding:28px;}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. FUNGSI UNTUK MEMBACA PIPELINE MODEL
# =========================================================
def find_step_with_attribute(container, attribute):
    """Mencari transformer/imputer/encoder berdasarkan atributnya."""
    steps = list(container.named_steps.values()) if hasattr(container, "named_steps") else [container]
    for step in steps:
        if hasattr(step, attribute):
            return step
    return None


def clean_options(values):
    options = []
    for value in values:
        if isinstance(value, np.generic):
            value = value.item()
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass
        options.append(value)
    return options


def get_default(defaults, column, fallback=0):
    try:
        value = float(defaults.get(column, fallback))
        if not np.isfinite(value):
            return float(fallback)
        return max(0.0, value)
    except (TypeError, ValueError):
        return float(fallback)


@st.cache_resource
def load_model(path):
    pipeline = joblib.load(path)

    if not hasattr(pipeline, "predict"):
        raise ValueError("Model tidak memiliki fungsi predict().")
    if not hasattr(pipeline, "named_steps"):
        raise ValueError("File model bukan pipeline scikit-learn.")
    if "preprocessor" not in pipeline.named_steps:
        raise ValueError("Komponen preprocessor tidak ditemukan.")

    preprocessor = pipeline.named_steps["preprocessor"]
    if not hasattr(preprocessor, "transformers_"):
        raise ValueError("Preprocessor belum terlatih atau bukan ColumnTransformer.")

    numeric_columns, categorical_columns = [], []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "num":
            numeric_columns = list(columns)
        elif name == "cat":
            categorical_columns = list(columns)

    if not numeric_columns or not categorical_columns:
        raise ValueError("Transformer num atau cat tidak ditemukan.")

    named = preprocessor.named_transformers_
    num_transformer = named["num"]
    cat_transformer = named["cat"]

    num_imputer = find_step_with_attribute(num_transformer, "statistics_")
    cat_imputer = find_step_with_attribute(cat_transformer, "statistics_")
    encoder = find_step_with_attribute(cat_transformer, "categories_")

    if num_imputer is None:
        raise ValueError("Imputer numerik tidak ditemukan.")
    if cat_imputer is None:
        raise ValueError("Imputer kategorikal tidak ditemukan.")
    if encoder is None:
        raise ValueError("One-Hot Encoder tidak ditemukan.")

    numeric_defaults = dict(zip(numeric_columns, num_imputer.statistics_))
    categorical_defaults = dict(zip(categorical_columns, cat_imputer.statistics_))
    category_options = {
        column: list(categories)
        for column, categories in zip(categorical_columns, encoder.categories_)
    }

    return pipeline, numeric_defaults, categorical_defaults, category_options


# =========================================================
# 4. MEMUAT MODEL
# =========================================================
if not MODEL_PATH.exists():
    st.error(
        "File best_food_delivery_pipeline.joblib tidak ditemukan. "
        "Pastikan file tersebut berada satu folder dengan file aplikasi."
    )
    st.stop()

try:
    model, numeric_defaults, categorical_defaults, category_options = load_model(str(MODEL_PATH))
    market_options = clean_options(category_options.get("market_id", []))
    store_options = clean_options(category_options.get("store_primary_category", []))
    protocol_options = clean_options(category_options.get("order_protocol", []))

    if not market_options or not store_options or not protocol_options:
        raise ValueError("Pilihan kategori market, toko, atau protocol tidak ditemukan.")

except Exception as error:
    st.error("Pipeline model gagal dimuat. Periksa file model dan dependensinya.")
    st.exception(error)
    st.stop()


# =========================================================
# 5. SESSION STATE DAN NAVIGASI
# =========================================================
if "nav_menu" not in st.session_state:
    st.session_state.nav_menu = "Dashboard"
if st.session_state.nav_menu not in PAGES:
    st.session_state.nav_menu = "Dashboard"
if "history" not in st.session_state:
    st.session_state.history = []
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


def go_to_prediction():
    # Callback mengubah menu sebelum Streamlit merender ulang halaman.
    st.session_state.nav_menu = "Prediksi"


with st.sidebar:
    st.markdown("""
    <div style="padding:18px 4px;">
        <div style="font-size:40px;">🚚</div>
        <div style="font-size:24px;font-weight:800;">Delivery.AI</div>
        <div style="font-size:11px;color:#B9C9DA;">Food Delivery Classification</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.caption("MAIN MENU")
    page = st.radio("Navigasi", PAGES, key="nav_menu", label_visibility="collapsed")
    st.divider()
    st.markdown("**MACHINE LEARNING MODEL**")
    st.write("Support Vector Classifier")
    st.caption("Kernel: RBF")
    st.caption("Parameter C: 1")
    st.caption("Kelas: 3 kategori")
    st.divider()
    st.caption("UAS Big Data dan Machine Learning")


def show_hero(label, title, description):
    st.markdown(
        f'<div class="hero"><small>{label}</small><h1>{title}</h1><p>{description}</p></div>',
        unsafe_allow_html=True
    )


# =========================================================
# 6. DASHBOARD
# =========================================================
if page == "Dashboard":
    show_hero(
        "FOOD DELIVERY ANALYTICS",
        "Welcome to Delivery.AI",
        "Sistem klasifikasi durasi pengantaran makanan menggunakan "
        "Machine Learning untuk membantu mengidentifikasi kategori waktu pengantaran."
    )

    st.markdown("## Ringkasan Sistem")
    st.caption("Informasi mengenai dataset dan model klasifikasi.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Data", "197.428", "Baris dataset")
    c2.metric("Jumlah Fitur", "16", "Fitur model")
    c3.metric("Jumlah Kategori", "3", "Cepat, Sedang, Lambat")

    st.markdown("## Performa Model")
    c1, c2, c3 = st.columns(3)
    c1.metric("Algoritma Terbaik", "SVC", "Support Vector Classifier")
    c2.metric("CV Macro F1", "49,31%", "Cross-validation")
    c3.metric("Test Accuracy", "48,65%", "Data pengujian")

    st.markdown("## Fitur Aplikasi")
    c1, c2, c3 = st.columns(3)
    c1.info("**Input Pesanan**\n\nMasukkan karakteristik pesanan makanan.")
    c2.info("**Klasifikasi Model**\n\nData diproses menggunakan pipeline SVC.")
    c3.info("**Hasil Prediksi**\n\nDapatkan kategori Cepat, Sedang, atau Lambat.")

    st.warning(
        "Hasil klasifikasi merupakan prediksi berdasarkan pola data pelatihan, "
        "bukan jaminan waktu pengantaran."
    )
    st.markdown("### Siap melakukan klasifikasi?")
    st.write("Pilih tombol di bawah untuk memasukkan informasi pesanan.")
    st.button(
        "🚀 Mulai Prediksi",
        type="primary",
        use_container_width=True,
        on_click=go_to_prediction
    )


# =========================================================
# 7. HALAMAN PREDIKSI
# =========================================================
elif page == "Prediksi":
    show_hero(
        "PREDICTION CENTER",
        "Prediksi Durasi Pengantaran",
        "Masukkan informasi pesanan untuk mendapatkan hasil klasifikasi durasi pengantaran makanan."
    )
    st.info(
        "Isi data berdasarkan informasi pesanan dan kondisi operasional. "
        "Gunakan data yang tersedia, bukan perkiraan."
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

    with st.form("prediction_form"):
        st.markdown("### 01. Informasi Pesanan")
        c1, c2, c3 = st.columns(3)
        with c1:
            market_id = st.selectbox(
                "Market ID", market_options,
                index=market_options.index(market_default),
                format_func=str,
                help="Kode pasar sesuai dataset."
            )
        with c2:
            store_category = st.selectbox(
                "Kategori Toko/Restoran", store_options,
                index=store_options.index(store_default),
                format_func=lambda value: str(value).replace("_", " ").title(),
                help="Kategori utama restoran."
            )
        with c3:
            order_protocol = st.selectbox(
                "Order Protocol", protocol_options,
                index=protocol_options.index(protocol_default),
                format_func=lambda value: f"Kode {value}",
                help="Kode metode pemesanan."
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            total_items = st.number_input(
                "Jumlah Seluruh Item", min_value=1,
                value=max(1, int(round(get_default(numeric_defaults, "total_items", 2)))),
                step=1
            )
        with c2:
            subtotal = st.number_input(
                "Subtotal Pesanan", min_value=0.0,
                value=get_default(numeric_defaults, "subtotal", 2000),
                step=1.0,
                help="Nilai mengikuti satuan asli dataset."
            )
        with c3:
            distinct_default = min(
                max(1, int(round(get_default(numeric_defaults, "num_distinct_items", 2)))),
                int(total_items)
            )
            num_distinct_items = st.number_input(
                "Jumlah Jenis Menu Berbeda", min_value=1,
                value=distinct_default, step=1
            )

        c1, c2 = st.columns(2)
        with c1:
            min_item_price = st.number_input(
                "Harga Menu Terendah", min_value=0.0,
                value=get_default(numeric_defaults, "min_item_price", 500),
                step=1.0
            )
        with c2:
            max_price_default = max(
                get_default(numeric_defaults, "max_item_price", 1500),
                get_default(numeric_defaults, "min_item_price", 500)
            )
            max_item_price = st.number_input(
                "Harga Menu Tertinggi", min_value=0.0,
                value=max_price_default, step=1.0
            )

        st.divider()
        st.markdown("### 02. Kondisi Mitra Pengantaran")
        c1, c2, c3 = st.columns(3)
        with c1:
            onshift = st.number_input(
                "Mitra Sedang Bertugas", min_value=0,
                value=max(0, int(round(get_default(numeric_defaults, "total_onshift_partners", 10)))),
                step=1
            )
        with c2:
            busy = st.number_input(
                "Mitra Sedang Sibuk", min_value=0,
                value=max(0, int(round(get_default(numeric_defaults, "total_busy_partners", 5)))),
                step=1
            )
        with c3:
            outstanding = st.number_input(
                "Pesanan Belum Terselesaikan", min_value=0,
                value=max(0, int(round(get_default(numeric_defaults, "total_outstanding_orders", 10)))),
                step=1
            )

        st.divider()
        st.markdown("### 03. Waktu Pemesanan")
        c1, c2 = st.columns(2)
        with c1:
            order_date = st.date_input("Tanggal Pesanan Dibuat", value=date.today())
        with c2:
            order_time = st.time_input("Jam Pesanan Dibuat", value=time(12, 0))

        st.caption(
            "Jam, hari dalam minggu, dan status akhir pekan akan dihitung otomatis."
        )
        submitted = st.form_submit_button(
            "🔍 KLASIFIKASIKAN DURASI PENGANTARAN",
            type="primary",
            use_container_width=True
        )

    if submitted:
        if min_item_price > max_item_price:
            st.error("Harga terendah tidak boleh lebih besar daripada harga tertinggi.")
        elif num_distinct_items > total_items:
            st.error("Jumlah jenis menu berbeda tidak boleh melebihi jumlah seluruh item.")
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
                "order_hour_sin": np.sin(2 * np.pi * hour / 24),
                "order_hour_cos": np.cos(2 * np.pi * hour / 24),
                "order_day_sin": np.sin(2 * np.pi * day_index / 7),
                "order_day_cos": np.cos(2 * np.pi * day_index / 7),
                "is_weekend": int(day_index >= 5)
            }
            input_df = pd.DataFrame([input_data], columns=FEATURES)

            try:
                prediction = str(model.predict(input_df)[0]).strip().title()
                result = {
                    "Waktu Prediksi": datetime.now().strftime("%d-%m-%Y %H:%M"),
                    "Hasil Klasifikasi": prediction,
                    "Kategori Toko": str(store_category),
                    "Jumlah Item": int(total_items),
                    "Tanggal Pesanan": order_date.strftime("%d-%m-%Y"),
                    "Jam Pesanan": order_time.strftime("%H:%M")
                }
                st.session_state.last_prediction = result
                st.session_state.history.insert(0, result)
                st.session_state.history = st.session_state.history[:100]
            except Exception as error:
                st.error("Prediksi gagal. Periksa kesesuaian input dengan pipeline model.")
                st.exception(error)

    # Hasil hanya muncul pada halaman Prediksi.
    if st.session_state.last_prediction is not None:
        result = st.session_state.last_prediction
        prediction = result["Hasil Klasifikasi"]
        st.divider()
        st.markdown("## Hasil Klasifikasi")
        st.caption(
            "Hasil berikut diperoleh dari proses klasifikasi menggunakan model SVC."
        )

        if prediction in CLASS_INFO:
            result_icon, result_description = CLASS_INFO[prediction]
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">HASIL PREDIKSI DELIVERY.AI</div>
                    <div style="font-size:48px;margin-top:15px;">{result_icon}</div>
                    <div class="result-name">{prediction.upper()}</div>
                    <div class="result-description">{result_description}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.info(f"Hasil klasifikasi model: {prediction}")

        st.markdown("### Ringkasan Informasi Pesanan")
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah Item", result["Jumlah Item"])
        c2.metric("Kategori Toko", result["Kategori Toko"])
        c3.metric("Kategori Durasi", prediction)

        with st.expander("Lihat Detail Informasi Pesanan"):
            detail_df = pd.DataFrame({
                "Informasi": list(result.keys()),
                "Nilai": list(result.values())
            })
            st.dataframe(detail_df, hide_index=True, use_container_width=True)

        st.warning(
            "Hasil merupakan klasifikasi berdasarkan pola data pelatihan, "
            "bukan estimasi waktu dalam menit dan bukan jaminan waktu pengantaran aktual."
        )
        if st.button("Bersihkan Hasil Prediksi"):
            st.session_state.last_prediction = None
            st.rerun()


# =========================================================
# 8. HALAMAN PANDUAN
# =========================================================
elif page == "Panduan":
    show_hero(
        "USER GUIDE",
        "Panduan Penggunaan",
        "Pelajari cara menggunakan Delivery.AI untuk melakukan klasifikasi durasi pengantaran."
    )
    st.markdown("## Cara Menggunakan Aplikasi")
    guide = [
        ("01. Buka Menu Prediksi", "Pilih menu Prediksi pada navigasi sebelah kiri."),
        ("02. Isi Informasi Pesanan", "Masukkan Market ID, kategori toko, Order Protocol, jumlah item, subtotal, dan harga menu."),
        ("03. Isi Kondisi Mitra Pengantaran", "Masukkan jumlah mitra yang bertugas, mitra yang sibuk, serta jumlah pesanan yang belum terselesaikan."),
        ("04. Masukkan Waktu Pemesanan", "Pilih tanggal dan jam ketika pesanan dibuat. Fitur waktu dihitung secara otomatis."),
        ("05. Jalankan Klasifikasi", "Klik tombol Klasifikasikan Durasi Pengantaran untuk memproses data menggunakan model SVC."),
        ("06. Baca Hasil Klasifikasi", "Sistem menampilkan hasil berupa Cepat, Sedang, atau Lambat."),
        ("07. Periksa Riwayat", "Buka menu Riwayat untuk melihat hasil klasifikasi selama sesi aplikasi.")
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
        ["Is Weekend", "Penanda pesanan dibuat pada akhir pekan."]
    ], columns=["Variabel", "Penjelasan"])
    st.dataframe(glossary, hide_index=True, use_container_width=True)
    st.info(
        "Gunakan data operasional atau data yang sesuai dengan dataset sebagai acuan. "
        "Hasil klasifikasi tidak menunjukkan estimasi waktu dalam menit."
    )


# =========================================================
# 9. HALAMAN RIWAYAT
# =========================================================
elif page == "Riwayat":
    show_hero(
        "PREDICTION HISTORY",
        "Riwayat Prediksi",
        "Lihat kembali hasil klasifikasi yang pernah dilakukan."
    )
    if st.session_state.history:
        st.markdown("## Ringkasan Aktivitas")
        st.metric("Jumlah Prediksi", len(st.session_state.history))
        st.markdown("## Daftar Riwayat")
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, hide_index=True, use_container_width=True)
        st.caption(
            "Riwayat disimpan sementara selama sesi aplikasi dan dapat hilang ketika sesi berakhir."
        )
        st.divider()
        if st.button("🗑️ Hapus Seluruh Riwayat"):
            st.session_state.history = []
            st.session_state.last_prediction = None
            st.rerun()
    else:
        st.info(
            "Belum ada riwayat prediksi. Silakan lakukan klasifikasi terlebih dahulu melalui menu Prediksi."
        )
        st.button("Mulai Prediksi", type="primary", on_click=go_to_prediction)


# =========================================================
# 10. HALAMAN TENTANG MODEL
# =========================================================
elif page == "Tentang Model":
    show_hero(
        "MODEL INFORMATION",
        "Tentang Model",
        "Informasi mengenai dataset, algoritma, preprocessing, dan evaluasi model klasifikasi."
    )
    st.markdown("## Informasi Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Data Awal", "197.428")
    c2.metric("Kolom Dataset", "14")
    c3.metric("Fitur Model", "16")

    st.divider()
    st.markdown("## Tujuan Penelitian")
    st.write(
        "Penelitian ini bertujuan membangun model Machine Learning untuk "
        "mengklasifikasikan durasi pengantaran makanan ke dalam tiga kategori, "
        "yaitu Cepat, Sedang, dan Lambat."
    )
    st.markdown("## Pembentukan Target")
    st.write(
        "Durasi pengantaran dihitung berdasarkan selisih actual_delivery_time "
        "dan created_at dalam satuan menit. Kategori dibentuk berdasarkan kuantil data training."
    )
    st.info(
        "Kategori menunjukkan kelompok relatif dalam dataset, bukan standar waktu layanan atau SLA resmi."
    )

    st.divider()
    st.markdown("## Algoritma Terbaik")
    c1, c2, c3 = st.columns(3)
    c1.metric("Algoritma", "SVC")
    c2.metric("Kernel", "RBF")
    c3.metric("Parameter C", "1")
    st.write(
        "Support Vector Classifier merupakan algoritma klasifikasi yang digunakan "
        "untuk membedakan data ke dalam beberapa kategori."
    )

    st.divider()
    st.markdown("## Evaluasi Model")
    c1, c2 = st.columns(2)
    c1.metric("CV Macro F1", "49,31%")
    c2.metric("Test Accuracy", "48,65%")
    st.caption(
        "Angka evaluasi merupakan hasil eksperimen di Google Colab, bukan tingkat keyakinan pada setiap prediksi."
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
    for number, description in enumerate(preprocessing_steps, start=1):
        st.markdown(f"**{number}.** {description}")

    st.divider()
    st.markdown("## Interpretasi Hasil")
    st.write(
        "Model menghasilkan klasifikasi berdasarkan pola yang dipelajari dari data pelatihan. "
        "Hasil tersebut digunakan sebagai informasi pendukung untuk mengidentifikasi kelompok durasi pengantaran."
    )
    st.warning(
        "Nilai Test Accuracy sebesar 48,65% menunjukkan bahwa performa model pada data pengujian masih terbatas. "
        "Oleh karena itu, hasil klasifikasi perlu diinterpretasikan secara hati-hati."
    )


# =========================================================
# 11. FOOTER
# =========================================================
st.markdown("""
<div class="footer">
    DELIVERY.AI | FOOD DELIVERY CLASSIFICATION
    <br><br>
    Proyek UAS Big Data dan Machine Learning
</div>
""", unsafe_allow_html=True)
