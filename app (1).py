    )
    st.stop()

try:
    model, numeric_defaults, categorical_modes, category_options = (
        load_model_and_metadata(str(MODEL_PATH))
    )

    market_options = clean_options(category_options["market_id"])
    store_options = clean_options(category_options["store_primary_category"])
    protocol_options = clean_options(category_options["order_protocol"])

    if not market_options or not store_options or not protocol_options:
        raise ValueError("Daftar kategori pada model tidak ditemukan.")

except Exception as error:
    st.error(
        "Model tidak dapat dibaca. Pastikan file joblib berasal dari "
        "pipeline final SVC yang digunakan di Google Colab."
    )
    st.exception(error)
    st.stop()


# =========================================================
# 4. SESSION STATE DAN NAVIGASI
# =========================================================

if "navigation" not in st.session_state:
    st.session_state.navigation = "Dashboard"

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


def navigate_to(page_name):
    st.session_state.navigation = page_name


with st.sidebar:
    st.markdown(
        """
        <div style="padding: 18px 4px 22px 4px;">
            <div style="font-size: 38px;">🚚</div>
            <div style="font-size: 23px; font-weight: 800; color: white;">
                Delivery.AI
            </div>
            <div style="font-size: 11px; color: #B9C9DA;">
                Food Delivery Classification
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.caption("NAVIGASI APLIKASI")

    st.radio(
        "Menu utama",
        options=[
            "Dashboard",
            "Prediksi",
            "Panduan",
            "Riwayat",
            "Tentang Model",
        ],
        key="navigation",
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("**MODEL YANG DIGUNAKAN**")
    st.markdown("Support Vector Classifier")
    st.caption("Kernel: RBF  •  C: 1")
    st.caption("Klasifikasi: 3 kategori")

    st.divider()
    st.caption("Proyek UAS Big Data dan Machine Learning")


page = st.session_state.navigation


# =========================================================
# 5. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">FOOD DELIVERY ANALYTICS</div>
            <h1>Selamat datang di Delivery.AI</h1>
            <p>
                Aplikasi klasifikasi durasi pengantaran makanan.
                Masukkan karakteristik pesanan dan kondisi operasional
                untuk mengetahui kategori durasi berdasarkan model SVC.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-heading">Ringkasan Sistem</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">'
        'Informasi singkat mengenai data dan model yang digunakan.'
        '</div>',
        unsafe_allow_html=True,
    )

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Data awal", "197.428", "baris")
    metric2.metric("Fitur model", "16", "setelah feature engineering")
    metric3.metric("Kategori", "3", "Cepat • Sedang • Lambat")

    st.markdown("")
    st.markdown(
        '<div class="section-heading">Apa yang dapat dilakukan aplikasi?</div>',
        unsafe_allow_html=True,
    )

    card1, card2, card3 = st.columns(3)

    with card1:
        st.markdown(
            """
            <div class="soft-card">
                <h3>🧾 Input Pesanan</h3>
                <p>
                    Masukkan informasi pesanan, kategori restoran,
                    nilai pesanan, serta kondisi mitra pengantaran.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with card2:
        st.markdown(
            """
            <div class="soft-card">
                <h3>🧠 Proses Klasifikasi</h3>
                <p>
                    Pipeline SVC memproses data menggunakan preprocessing
                    yang sama dengan proses pelatihan di Google Colab.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
