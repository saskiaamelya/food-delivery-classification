import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from datetime import date, time


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Delivery.AI | Food Classification",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path(__file__).parent / "best_food_delivery_pipeline.joblib"


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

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
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 8px 5px;
}

[data-testid="stHeader"] {
    background: transparent;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg, #14243A, #285A89);
    padding: 38px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 32px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    color: #D7E5F5;
    font-size: 15px;
}

.eyebrow {
    color: #9FC8F4;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.section-title {
    color: #172B46;
    font-size: 23px;
    font-weight: 700;
    margin-top: 12px;
    margin-bottom: 15px;
}

.info-card {
    background: white;
    border: 1px solid #E2E8F0;
    padding: 22px;
    border-radius: 16px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #172B46;
    font-size: 17px;
}

.info-card p {
    color: #64748B;
    font-size: 13px;
}

.result-card {
    background: white;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    border: 1px solid #E2E8F0;
    margin-top: 20px;
}

.result-label {
    color: #64748B;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 1px;
}

.result-value {
    font-size: 36px;
    font-weight: 800;
    margin: 12px 0;
}

.result-desc {
    color: #64748B;
    font-size: 13px;
}

.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 12px;
    padding: 25px 0 5px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E2E8F0;
    padding: 17px;
    border-radius: 14px;
}

div[data-testid="stForm"] {
    background: white;
    border: 1px solid #E2E8F0;
    padding: 22px;
    border-radius: 16px;
}

.stButton button,
.stFormSubmitButton button {
    background-color: #245D9B;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 600;
    min-height: 45px;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background-color: #173F6B;
    color: white;
}

h1, h2, h3 {
    color: #172B46;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD MACHINE LEARNING MODEL
# ==================================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    preprocessor = model.named_steps["preprocessor"]

    cat_pipeline = preprocessor.named_transformers_["cat"]
    encoder = cat_pipeline.named_steps["onehot"]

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

    num_pipeline = preprocessor.named_transformers_["num"]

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
            num_pipeline.named_steps["imputer"].statistics_
        )
    )

    return model, categories, medians


try:

    model, categories, medians = load_model()

except Exception as e:

    st.error(f"Model gagal dimuat: {e}")
    st.stop()


def get_default(name, fallback=1.0):

    value = medians.get(name, fallback)

    if not np.isfinite(value):
        return float(fallback)

    return max(0.0, float(value))


# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.markdown("""
    <div style="padding:20px 5px 25px;">
        <div style="font-size:38px;">🚚</div>
        <h2 style="color:white; margin:0;">Delivery.AI</h2>
        <p style="color:#AFC4DC; font-size:12px;">
            Smart Classification System
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("**MAIN MENU**")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Prediction",
            "About Model"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("""
    <div style="padding:10px 5px;">
        <p style="font-size:11px; color:#AFC4DC;">
            MACHINE LEARNING MODEL
        </p>
        <h4 style="color:white;">Support Vector Classifier</h4>
        <p style="font-size:12px; color:#AFC4DC;">
            Kernel: RBF<br>
            Parameter C: 1
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# 5. DASHBOARD PAGE
# ==================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">FOOD DELIVERY ANALYTICS</div>
        <h1>Welcome to Delivery.AI</h1>
        <p>
            Sistem klasifikasi durasi pengantaran makanan
            menggunakan Machine Learning untuk membantu
            mengidentifikasi kategori waktu pengantaran.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Model Performance Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Algorithm",
        "SVC",
        "Support Vector Classifier"
    )

    col2.metric(
        "CV Macro F1",
        "49.31%",
        "Cross-validation"
    )

    col3.metric(
        "Test Accuracy",
        "48.65%",
        "Testing dataset"
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Classification Categories</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("""
        <div class="info-card">
            <h3>🚀 Cepat</h3>
            <p>
                Kategori untuk pesanan yang termasuk
                dalam kelompok durasi pengantaran cepat
                berdasarkan klasifikasi model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown("""
        <div class="info-card">
            <h3>⏱️ Sedang</h3>
            <p>
                Kategori untuk pesanan yang termasuk
                dalam kelompok durasi pengantaran sedang
                berdasarkan klasifikasi model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c3:

        st.markdown("""
        <div class="info-card">
            <h3>🐢 Lambat</h3>
            <p>
                Kategori untuk pesanan yang termasuk
                dalam kelompok durasi pengantaran lambat
                berdasarkan klasifikasi model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(
        '<div class="section-title">How It Works</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.info("**01 — Input Data**\n\nMasukkan karakteristik pesanan.")

    col2.info("**02 — Model Processing**\n\nModel SVC melakukan klasifikasi.")

    col3.info("**03 — Prediction Result**\n\nHasil berupa Cepat, Sedang, atau Lambat.")

    st.markdown("""
    <div class="footer">
        DELIVERY.AI | FOOD DELIVERY CLASSIFICATION
        <br>
        Machine Learning Academic Project
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# 6. PREDICTION PAGE
# ==================================================

elif page == "Prediction":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">PREDICTION CENTER</div>
        <h1>Delivery Duration Prediction</h1>
        <p>
            Masukkan informasi pesanan untuk mendapatkan
            hasil klasifikasi durasi pengantaran makanan.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Order Information</div>',
        unsafe_allow_html=True
    )

    with st.form("prediction_form"):

        st.markdown("**01. Informasi Pesanan**")

        col1, col2, col3 = st.columns(3)

        with col1:

            market_id = st.selectbox(
                "Market ID",
                categories["market_id"]
            )

            total_items = st.number_input(
                "Total Items",
                min_value=0.0,
                value=get_default("total_items", 2),
                step=1.0
            )

        with col2:

            store_category = st.selectbox(
                "Store Category",
                categories["store_primary_category"]
            )

            subtotal = st.number_input(
                "Subtotal",
                min_value=0.0,
                value=get_default("subtotal", 2000)
            )

        with col3:

            order_protocol = st.selectbox(
                "Order Protocol",
                categories["order_protocol"]
            )

            num_distinct_items = st.number_input(
                "Distinct Items",
                min_value=0.0,
                value=min(
                    get_default("num_distinct_items", 2),
                    get_default("total_items", 2)
                ),
                step=1.0
            )

        col4, col5 = st.columns(2)

        with col4:

            min_item_price = st.number_input(
                "Minimum Item Price",
                min_value=0.0,
                value=get_default("min_item_price", 500)
            )

        with col5:

            max_item_price = st.number_input(
                "Maximum Item Price",
                min_value=0.0,
                value=max(
                    get_default("max_item_price", 1500),
                    get_default("min_item_price", 500)
                )
            )

        st.markdown("---")

        st.markdown("**02. Delivery Partner Information**")

        col6, col7, col8 = st.columns(3)

        with col6:

            onshift = st.number_input(
                "Onshift Partners",
                min_value=0.0,
                value=get_default("total_onshift_partners", 10)
            )

        with col7:

            busy = st.number_input(
                "Busy Partners",
                min_value=0.0,
                value=get_default("total_busy_partners", 5)
            )

        with col8:

            outstanding = st.number_input(
                "Outstanding Orders",
                min_value=0.0,
                value=get_default("total_outstanding_orders", 10)
            )

        st.markdown("---")

        st.markdown("**03. Order Time Information**")

        col9, col10 = st.columns(2)

        with col9:

            order_date = st.date_input(
                "Order Date",
                value=date.today()
            )

        with col10:

            order_time = st.time_input(
                "Order Time",
                value=time(12, 0)
            )

        st.markdown("")

        submit = st.form_submit_button(
            "🔍  CLASSIFY DELIVERY DURATION",
            use_container_width=True
        )

    # ==============================================
    # 7. PREDICTION PROCESS
    # ==============================================

    if submit:

        if total_items < num_distinct_items:

            st.error(
                "Distinct Items tidak boleh melebihi Total Items."
            )

        elif min_item_price > max_item_price:

            st.error(
                "Minimum Item Price tidak boleh melebihi Maximum Item Price."
            )

        else:

            hour = order_time.hour
            day = order_date.weekday()

            hour_sin = np.sin(2 * np.pi * hour / 24)
            hour_cos = np.cos(2 * np.pi * hour / 24)

            day_sin = np.sin(2 * np.pi * day / 7)
            day_cos = np.cos(2 * np.pi * day / 7)

            is_weekend = int(day >= 5)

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
                "order_hour_sin": hour_sin,
                "order_hour_cos": hour_cos,
                "order_day_sin": day_sin,
                "order_day_cos": day_cos,
                "is_weekend": is_weekend

            }])

            try:

                prediction = model.predict(input_data)[0]

                st.markdown("---")

                st.markdown(
                    '<div class="section-title">Prediction Result</div>',
                    unsafe_allow_html=True
                )

                if prediction == "Cepat":

                    icon = "🚀"
                    color = "#15803D"
                    description = "Kategori pengantaran Cepat."

                elif prediction == "Sedang":

                    icon = "⏱️"
                    color = "#B7791F"
                    description = "Kategori pengantaran Sedang."

                else:

                    icon = "🐢"
                    color = "#B91C1C"
                    description = "Kategori pengantaran Lambat."

                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">
                        DELIVERY CLASSIFICATION RESULT
                    </div>
                    <div style="font-size:48px; margin:15px;">
                        {icon}
                    </div>
                    <div class="result-value" style="color:{color};">
                        {prediction.upper()}
                    </div>
                    <div class="result-desc">
                        {description}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                with st.expander("View Input Details"):

                    st.dataframe(
                        input_data,
                        use_container_width=True
                    )

                st.caption(
                    "Hasil merupakan kategori klasifikasi model, "
                    "bukan estimasi waktu pengantaran dalam menit."
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")


# ==================================================
# 8. ABOUT MODEL PAGE
# ==================================================

elif page == "About Model":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">MODEL INFORMATION</div>
        <h1>About Machine Learning Model</h1>
        <p>
            Informasi algoritma, parameter, dan performa
            model klasifikasi durasi pengantaran makanan.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Selected Algorithm</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h3>Support Vector Classifier (SVC)</h3>
        <p>
            SVC merupakan algoritma supervised learning
            yang digunakan untuk melakukan klasifikasi
            berdasarkan pola pada data.
        </p>
        <p>
            Model terbaik diperoleh melalui proses
            hyperparameter tuning menggunakan GridSearchCV.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", "SVC")
    col2.metric("Kernel", "RBF")
    col3.metric("C Parameter", "1")

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Model Evaluation</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Cross Validation Macro F1",
        "0.4931"
    )

    col2.metric(
        "Testing Macro F1",
        "0.4787"
    )

    evaluation_data = pd.DataFrame({
        "Evaluation Metric": [
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Macro F1-Score"
        ],
        "Score": [
            0.4865,
            0.4800,
            0.4865,
            0.4787
        ]
    })

    st.dataframe(
        evaluation_data,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Nilai evaluasi menunjukkan performa model pada "
        "dataset pengujian. Hasil ini menjadi dasar untuk "
        "pengembangan model lebih lanjut."
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Model Development Process</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    1. Data preparation and cleaning.
    2. Exploratory Data Analysis (EDA).
    3. Data preprocessing.
    4. Train-test split.
    5. Model comparison.
    6. Stratified 5-Fold Cross-Validation.
    7. Hyperparameter tuning.
    8. Model evaluation and saving.
    """)


# ==================================================
# 9. FOOTER
# ==================================================

st.markdown("""
<div class="footer">
    DELIVERY.AI | FOOD DELIVERY CLASSIFICATION
    <br>
    Developed using Python, Streamlit and Machine Learning
</div>
""", unsafe_allow_html=True)
