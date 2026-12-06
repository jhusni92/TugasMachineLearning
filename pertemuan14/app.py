
import streamlit as st
import pandas as pd
import pickle
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Prediksi Diabetes",
    page_icon="🩺",
    layout="centered"
)

# Memuat kedua model
with open(os.path.join(BASE_DIR, "model_terbaik.pkl"), "rb") as file:
    model_rf = pickle.load(file)

with open(os.path.join(BASE_DIR, "model_logistic_regression.pkl"), "rb") as file:
    model_lr = pickle.load(file)

# Memuat informasi model
with open(os.path.join(BASE_DIR, "model_meta.json"), "r") as file:
    metadata = json.load(file)

st.title("Aplikasi Prediksi Diabetes")
st.write("Aplikasi prediksi diabetes menggunakan algoritma Logistic Regression dan Random Forest.")

st.info("Silakan masukkan data pasien pada formulir berikut.")

pregnancies = st.number_input("Jumlah Kehamilan", min_value=0, max_value=20, value=1)
glucose = st.number_input("Kadar Glukosa", min_value=0, max_value=300, value=120)
blood_pressure = st.number_input("Tekanan Darah", min_value=0, max_value=200, value=70)
skin_thickness = st.number_input("Ketebalan Kulit", min_value=0, max_value=100, value=20)
insulin = st.number_input("Insulin", min_value=0, max_value=900, value=79)
bmi = st.number_input("BMI", min_value=0.0, max_value=80.0, value=25.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
age = st.number_input("Usia", min_value=1, max_value=120, value=30)

if st.button("Prediksi Diabetes"):
    data = pd.DataFrame([[
        pregnancies, glucose, blood_pressure,
        skin_thickness, insulin, bmi, dpf, age
    ]], columns=[
        "Pregnancies", "Glucose", "BloodPressure",
        "SkinThickness", "Insulin", "BMI",
        "DiabetesPedigreeFunction", "Age"
    ])

    # Prediksi Logistic Regression
    hasil_lr = model_lr.predict(data)[0]
    prob_lr = model_lr.predict_proba(data)[0][1] * 100

    # Prediksi Random Forest
    hasil_rf = model_rf.predict(data)[0]
    prob_rf = model_rf.predict_proba(data)[0][1] * 100

    st.subheader("Hasil Prediksi")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Logistic Regression**")
        if hasil_lr == 1:
            st.error("Terindikasi Diabetes")
        else:
            st.success("Tidak Terindikasi Diabetes")
        st.write(f"Probabilitas: {prob_lr:.2f}%")

    with col2:
        st.write("**Random Forest**")
        if hasil_rf == 1:
            st.error("Terindikasi Diabetes")
        else:
            st.success("Tidak Terindikasi Diabetes")
        st.write(f"Probabilitas: {prob_rf:.2f}%")

st.caption("Model terbaik: Random Forest")
