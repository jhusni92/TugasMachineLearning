import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(
    page_title="Prediksi Diabetes",
    page_icon="🩺",
    layout="wide"
)

# =========================
# TAMPILAN
# =========================
st.markdown("""
<style>
    .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    h1 {font-size: 2.15rem !important; font-weight: 700;}
    h2 {font-size: 1.65rem !important; font-weight: 650;}
    h3 {font-size: 1.25rem !important;}
    p, label, .stMarkdown, .stText, .stCaption {
        font-size: 1.02rem !important;
    }
    div[data-testid="stNumberInput"] label,
    div[data-testid="stSelectbox"] label {
        font-size: 1rem !important;
        font-weight: 600 !important;
    }
    div.stButton > button {
        width: 100%;
        min-height: 2.8rem;
        font-size: 1.05rem;
        font-weight: 600;
    }
    div[data-testid="stAlert"] {
        font-size: 1.02rem;
    }
</style>
""", unsafe_allow_html=True)

st.title("🩺 Aplikasi Prediksi Diabetes")
st.write("Aplikasi prediksi diabetes menggunakan tiga algoritma Machine Learning.")
st.divider()

# =========================
# PILIH ALGORITMA
# =========================
st.subheader("Pilih Algoritma")
pilihan_model = st.selectbox(
    "Algoritma yang digunakan",
    ["Random Forest", "Logistic Regression", "Support Vector Machine (SVM)"]
)

file_model = {
    "Random Forest": "model_terbaik.pkl",
    "Logistic Regression": "model_logistic_regression.pkl",
    "Support Vector Machine (SVM)": "model_svm.pkl"
}

# =========================
# FORM INPUT PASIEN
# =========================
st.subheader("Masukkan Data Pasien")
st.caption("Isi seluruh data pasien pada kolom berikut.")

with st.form("form_prediksi"):
    kolom_kiri, kolom_kanan = st.columns(2)

    with kolom_kiri:
        pregnancies = st.number_input("Jumlah Kehamilan", min_value=0, max_value=20, value=1)
        glucose = st.number_input("Kadar Glukosa", min_value=0, max_value=300, value=120)
        blood_pressure = st.number_input("Tekanan Darah", min_value=0, max_value=200, value=70)
        skin_thickness = st.number_input("Ketebalan Kulit", min_value=0, max_value=100, value=20)

    with kolom_kanan:
        insulin = st.number_input("Kadar Insulin", min_value=0, max_value=900, value=80)
        bmi = st.number_input("BMI", min_value=0.0, max_value=80.0, value=25.0, step=0.1)
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.50, step=0.01)
        age = st.number_input("Usia", min_value=1, max_value=120, value=30)

    submitted = st.form_submit_button("🔍 Prediksi Diabetes")

# =========================
# PROSES PREDIKSI
# =========================
if submitted:
    nama_file = file_model[pilihan_model]

    if not os.path.exists(nama_file):
        st.error(
            f"File model '{nama_file}' belum ditemukan. "
            "Pastikan file model tersebut sudah diunggah ke folder/repository aplikasi."
        )
    else:
        try:
            with open(nama_file, "rb") as file:
                model = pickle.load(file)

            data = pd.DataFrame([[
                pregnancies, glucose, blood_pressure,
                skin_thickness, insulin, bmi, dpf, age
            ]], columns=[
                "Pregnancies", "Glucose", "BloodPressure",
                "SkinThickness", "Insulin", "BMI",
                "DiabetesPedigreeFunction", "Age"
            ])

            hasil = model.predict(data)[0]

            st.divider()
            st.subheader("Hasil Prediksi")

            if hasil == 1:
                st.error("Hasil model: Terindikasi Diabetes")
            else:
                st.success("Hasil model: Tidak Terindikasi Diabetes")

            if hasattr(model, "predict_proba"):
                probabilitas = model.predict_proba(data)[0][1] * 100
                st.metric("Probabilitas Prediksi Kelas Diabetes", f"{probabilitas:.2f}%")
            else:
                st.warning(
                    "Model SVM saat ini belum menyediakan probabilitas. "
                    "Untuk menampilkan persentase, model SVM perlu dilatih ulang "
                    "dengan parameter probability=True."
                )

            st.caption(
                f"Algoritma yang digunakan: {pilihan_model}. "
                "Hasil ini hanya untuk keperluan akademik dan bukan diagnosis medis."
            )

        except Exception as e:
            st.error(f"Terjadi kesalahan saat menjalankan model: {e}")

st.divider()
st.caption("Aplikasi Mini Project Machine Learning – Prediksi Diabetes")
