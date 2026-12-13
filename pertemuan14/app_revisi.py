import os
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Diabetes", page_icon="🩺", layout="wide")

# Tampilan lebih besar dan rapi
st.markdown("""
<style>
.block-container {max-width:1250px; padding-top:2rem; padding-bottom:2rem;}
h1 {font-size:2.15rem !important; font-weight:700 !important;}
h2 {font-size:1.55rem !important; font-weight:650 !important;}
p, label, .stMarkdown {font-size:1.02rem !important;}
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label {font-size:1rem !important; font-weight:600 !important;}
div[data-testid="stFormSubmitButton"] button {
    width:100%; min-height:2.8rem; font-size:1.05rem !important; font-weight:600 !important;
}
</style>
""", unsafe_allow_html=True)

# Cari file model pada folder yang sama dengan app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_FILES = {
    "Random Forest": "model_terbaik.pkl",
    "Logistic Regression": "model_logistic_regression.pkl",
    "Support Vector Machine (SVM)": "model_svm.pkl"
}

FEATURE_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

st.title("🩺 Aplikasi Prediksi Diabetes")
st.write("Aplikasi prediksi diabetes menggunakan tiga algoritma Machine Learning.")
st.divider()

st.subheader("Pilih Algoritma")
pilihan_model = st.selectbox(
    "Algoritma yang digunakan",
    ["Random Forest", "Logistic Regression", "Support Vector Machine (SVM)"]
)

st.subheader("Masukkan Data Pasien")
st.caption("Masukkan data pasien pada kolom berikut.")

with st.form("form_prediksi_diabetes"):
    kiri, kanan = st.columns(2)

    with kiri:
        pregnancies = st.number_input("Jumlah Kehamilan", 0, 20, 1)
        glucose = st.number_input("Kadar Glukosa", 0, 300, 120)
        blood_pressure = st.number_input("Tekanan Darah", 0, 200, 70)
        skin_thickness = st.number_input("Ketebalan Kulit", 0, 100, 20)

    with kanan:
        insulin = st.number_input("Kadar Insulin", 0, 900, 80)
        bmi = st.number_input("BMI", 0.0, 80.0, 25.0, step=0.1)
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.50, step=0.01)
        age = st.number_input("Usia", 1, 120, 30)

    submitted = st.form_submit_button("🔍 Prediksi Diabetes")

if submitted:
    nama_file = MODEL_FILES[pilihan_model]
    lokasi_model = os.path.join(BASE_DIR, nama_file)

    if not os.path.isfile(lokasi_model):
        st.error(
            f"File model '{nama_file}' tidak ditemukan. "
            "Pastikan file tersebut berada satu folder dengan app.py "
            "dan sudah diunggah ke GitHub."
        )
    else:
        try:
            with open(lokasi_model, "rb") as file:
                model = pickle.load(file)

            data = pd.DataFrame([[
                pregnancies, glucose, blood_pressure, skin_thickness,
                insulin, bmi, dpf, age
            ]], columns=FEATURE_COLUMNS)

            hasil = int(model.predict(data)[0])

            st.divider()
            st.subheader("Hasil Prediksi")

            if hasil == 1:
                st.error("Hasil model: Terindikasi Diabetes")
            else:
                st.success("Hasil model: Tidak Terindikasi Diabetes")

            if hasattr(model, "predict_proba"):
                probabilitas = float(model.predict_proba(data)[0][1]) * 100
                st.caption("Probabilitas Prediksi Kelas Diabetes")
                st.markdown(
                    f"<h2 style='font-size:2rem'>{probabilitas:.2f}%</h2>",
                    unsafe_allow_html=True
                )
            else:
                st.info(
                    "SVM berhasil melakukan klasifikasi, tetapi model ini belum "
                    "mendukung probabilitas. Untuk menampilkan persentase, latih "
                    "ulang SVM menggunakan SVC(probability=True)."
                )

            st.caption(
                f"Algoritma yang digunakan: {pilihan_model}. "
                "Hasil ini hanya untuk keperluan akademik dan bukan diagnosis medis."
            )

        except Exception as error:
            st.error(f"Terjadi kesalahan saat memuat atau menjalankan model: {error}")

st.divider()
st.caption("Mini Project Machine Learning – Prediksi Diabetes")
