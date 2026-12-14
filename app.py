import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Prediksi Kategori Sleep Debt",
    page_icon="🌙",
    layout="wide"
)

# Fungsi feature engineering (harus sama persis dengan yang dipakai saat training di Colab)
def add_sleep_habit_features(df_in):
    df_out = df_in.copy()
    if {'bedtime_phone_minutes', 'screen_brightness_pct'}.issubset(df_out.columns):
        df_out['evening_screen_load'] = (
            df_out['bedtime_phone_minutes'].fillna(0)
            * (df_out['screen_brightness_pct'].fillna(0) / 100.0)
        )
    if {'bedtime_phone_minutes', 'physical_activity_min'}.issubset(df_out.columns):
        df_out['phone_to_activity_ratio'] = (
            df_out['bedtime_phone_minutes'].fillna(0)
            / (df_out['physical_activity_min'].fillna(0).clip(lower=0) + 1.0)
        )
    return df_out

@st.cache_resource
def load_model():
    return joblib.load('model_sleep_debt.joblib')

# Header Aplikasi
st.title("🌙 Sistem Prediksi Kategori Sleep Debt")
st.markdown(
    "Aplikasi klasifikasi berbasis *Machine Learning* untuk memprediksi risiko kategori **Sleep Debt** "
    "berdasarkan kebiasaan penggunaan layar (*screen time*) dan aktivitas harian."
)
st.divider()

try:
    model = load_model()
except Exception as e:
    st.error(f"File `model_sleep_debt.joblib` tidak ditemukan atau gagal dimuat. Detail: {e}")
    st.stop()

# Tab Navigasi: Prediksi Tunggal vs Upload CSV
tab1, tab2 = st.tabs(["🧍 Prediksi Individual", "📂 Prediksi Batch (Upload CSV)"])

with tab1:
    with st.form("form_prediksi_tunggal"):
        st.subheader("Masukkan Data Kebiasaan Tidur & Layar")
        col1, col2 = st.columns(2)

        with col1:
            bedtime_phone_minutes = st.number_input("Durasi Main HP Sebelum Tidur (menit)", min_value=0, max_value=480, value=60, step=5)
            screen_brightness_pct = st.slider("Kecerahan Layar (%)", min_value=0, max_value=100, value=50)
            caffeine_post_5pm_mg = st.number_input("Konsumsi Kafein Setelah Jam 5 Sore (mg)", min_value=0, max_value=600, value=0, step=10)
            physical_activity_min = st.number_input("Durasi Aktivitas Fisik Harian (menit)", min_value=0, max_value=300, value=30, step=5)
            blue_light_filter_active = st.selectbox(
                "Filter Cahaya Biru (Blue Light Filter) Aktif?",
                options=[True, False],
                format_func=lambda x: "Ya (Aktif)" if x else "Tidak"
            )

        with col2:
            # Sesuaikan daftar opsi di bawah ini jika output print unik di Colab berbeda
            occupation_type = st.selectbox("Jenis Pekerjaan", ["Student", "Office Worker", "Remote Worker", "Shift Worker", "Freelancer", "Other"])
            chronotype = st.selectbox("Kronotipe Tidur", ["Morning Lark", "Intermediate", "Night Owl"])
            gender = st.selectbox("Jenis Kelamin", ["Male", "Female", "Other"])
            primary_bedtime_app = st.selectbox("Aplikasi Utama Sebelum Tidur", ["Social Media", "Video Streaming", "Gaming", "Reading", "Messaging", "Work/Email"])

        submitted = st.form_submit_button("🔍 Prediksi Sekarang", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            'bedtime_phone_minutes': bedtime_phone_minutes,
            'caffeine_post_5pm_mg': caffeine_post_5pm_mg,
            'physical_activity_min': physical_activity_min,
            'screen_brightness_pct': screen_brightness_pct,
            'blue_light_filter_active': blue_light_filter_active,
            'occupation_type': occupation_type,
            'chronotype': chronotype,
            'gender': gender,
            'primary_bedtime_app': primary_bedtime_app
        }])

        input_eng = add_sleep_habit_features(input_df)
        pred_class = model.predict(input_eng)[0]

        st.subheader("📊 Hasil Prediksi")
        st.success(f"Kategori Sleep Debt: **{pred_class}**")

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_eng)[0]
            proba_df = pd.DataFrame({
                "Kategori": model.classes_,
                "Probabilitas (%)": np.round(proba * 100, 2)
            }).sort_values(by="Probabilitas (%)", ascending=False)

            c_left, c_right = st.columns(2)
            with c_left:
                st.dataframe(proba_df, use_container_width=True, hide_index=True)
            with c_right:
                st.bar_chart(proba_df.set_index("Kategori"))

        st.info(
            "**Rekomendasi Praktis:** Kurangi paparan layar minimal 30–60 menit sebelum jam tidur, "
            "aktifkan *blue light filter*, turunkan kecerahan layar, dan batasi kafein pada sore/malam hari."
        )

with tab2:
    st.subheader("Upload File CSV untuk Prediksi Banyak Data")
    uploaded_file = st.file_uploader("Pilih file CSV (harus memiliki kolom fitur yang sama)", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Pratinjau Data:")
        st.dataframe(batch_df.head(), use_container_width=True)

        if st.button("Proses Prediksi Batch"):
            try:
                batch_eng = add_sleep_habit_features(batch_df)
                batch_df['Predicted_Sleep_Debt'] = model.predict(batch_eng)
                st.success("Prediksi batch selesai!")
                st.dataframe(batch_df.head(20), use_container_width=True)

                csv_out = batch_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="⬇️ Unduh Hasil Prediksi (CSV)",
                    data=csv_out,
                    file_name="hasil_prediksi_sleep_debt.csv",
                    mime="text/csv"
                )
            except Exception as e:
                st.error(f"Gagal memproses CSV. Pastikan kolom fitur sesuai. Detail: {e}")