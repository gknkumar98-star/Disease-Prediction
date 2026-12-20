import joblib
import pandas as pd
import streamlit as st

st.title("Breast Cancer Predictor")
model, means = joblib.load("model.pkl")

vals = {f: st.number_input(f, value=float(round(v, 4))) for f, v in means.items()}

if st.button("Predict"):
    p = model.predict(pd.DataFrame([vals]))[0]
    st.subheader("Benign" if p == 1 else "Malignant (high risk)")
