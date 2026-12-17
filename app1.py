import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ---------- Load model, preprocessor and data ----------
@st.cache_resource
def load_files():
    dtr = pickle.load(open('dtr.pkl', 'rb'))
    preprocessor = pickle.load(open('preprocessor.pkl', 'rb'))
    return dtr, preprocessor

@st.cache_data
def load_data():
    return pd.read_csv('yield_df.csv.csv')

dtr, preprocessor = load_files()
df = load_data()

# ---------- Prediction function (copied from crop-yield.py) ----------
def prediction(Year, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp, Area, Item):
    features = np.array([[Year, average_rain_fall_mm_per_year, pesticides_tonnes,
                          avg_temp, Area, Item]], dtype=object)
    transformed_features = preprocessor.transform(features)
    predicted_yield = dtr.predict(transformed_features).reshape(1, -1)
    return predicted_yield[0][0]

# ---------- Website UI ----------
st.title("🌾 Crop Yield Prediction")
st.write("Enter the details below to predict the crop yield.")

col1, col2 = st.columns(2)

with col1:
    Year = st.number_input("Year", min_value=1990, max_value=2035, value=2013)
    rain = st.number_input("Average rainfall (mm/year)", value=1485.0)
    pesticides = st.number_input("Pesticides (tonnes)", value=121.0)

with col2:
    temp = st.number_input("Average temperature (°C)", value=16.37)
    Area = st.selectbox("Country / Area", sorted(df['Area'].unique()))
    Item = st.selectbox("Crop", sorted(df['Item'].unique()))

if st.button("Predict Yield"):
    result = prediction(Year, rain, pesticides, temp, Area, Item)
    st.success(f"Predicted yield: {result:,.2f} hg/ha")