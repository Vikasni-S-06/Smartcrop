# =====================================
# SMARTCROP ADVISOR – FINAL FULL VERSION
# =====================================

import streamlit as st
import folium
from streamlit_folium import st_folium
import requests
import numpy as np
import pandas as pd
import random
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="SmartCrop Advisor", layout="centered")
st.title("🌾 SmartCrop Advisor")

# ---------------- API KEY ----------------
OPENWEATHER_API_KEY = "97a7e1271940a389ebb19099dcd9fe9c"

# ---------------- LOAD DATA ----------------
crop_df = pd.read_csv("Crop_recommendation.csv")

# ---------------- TRAIN MODEL ----------------
X = crop_df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = crop_df['label']

le = LabelEncoder()
y_enc = le.fit_transform(y)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y_enc)

# ---------------- WEATHER FUNCTION ----------------
def get_weather(lat, lon):
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "lat": lat,
        "lon": lon,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric"
    }
    r = requests.get(url, params=params)
    if r.status_code == 200:
        d = r.json()
        return (
            d["main"]["temp"],
            d["main"]["humidity"],
            d.get("rain", {}).get("1h", 0.0),
            d["weather"][0]["description"].capitalize(),
            d.get("name", "Selected location")
        )
    return None, None, None, None, None

# ---------------- DAILY CLIMATE ALERT ----------------
def climate_alert(temp, hum, rain):
    alerts = []
    if rain > 1:
        alerts.append("🌧 Rain expected today – avoid irrigation")
    if temp > 35:
        alerts.append("🔥 High temperature – risk of heat stress")
    if hum > 75:
        alerts.append("💧 High humidity – pest & fungal risk")
    if not alerts:
        alerts.append("✅ Weather conditions are favorable today")
    return alerts

# ---------------- REGIONAL CROP INFERENCE ----------------
def regional_crops(temp, hum, ph):
    crops = []
    if temp > 25 and hum > 60:
        crops += ["Rice", "Sugarcane"]
    if 20 <= temp <= 30:
        crops += ["Maize", "Groundnut"]
    if ph < 5.5:
        crops += ["Pineapple", "Sweet potato"]
    elif ph <= 7.5:
        crops += ["Cotton", "Tomato", "Chilli"]
    else:
        crops += ["Millet", "Sorghum"]
    return list(set(crops))

# ---------------- MAP ----------------
st.subheader("📍 Select Location on Map")

m = folium.Map(location=[20.5937, 78.9629], zoom_start=5)
m.add_child(folium.LatLngPopup())
map_data = st_folium(m, height=400, width=700)

# Session state
if "weather" not in st.session_state:
    st.session_state.weather = None

if map_data:
    clicked = map_data.get("last_clicked") or map_data.get("last_object_clicked")
    if clicked:
        lat, lon = clicked["lat"], clicked["lng"]
        temp, hum, rain, desc, place = get_weather(lat, lon)

        st.session_state.weather = (temp, hum, rain)

        st.success(f"📌 {place}")
        c1, c2, c3 = st.columns(3)
        c1.metric("🌡 Temperature (°C)", round(temp, 1))
        c2.metric("💧 Humidity (%)", hum)
        c3.metric("🌧 Rainfall (mm)", rain)

# ---------------- SOIL INPUT ----------------
st.subheader("🌱 Soil Parameters")

with st.form("soil_form"):
    N = st.number_input("Nitrogen (N)", 0, 200, 50)
    P = st.number_input("Phosphorus (P)", 0, 200, 30)
    K = st.number_input("Potassium (K)", 0, 300, 20)
    ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)
    submit = st.form_submit_button("Get Recommendation")

# ---------------- OUTPUT ----------------
if submit:
    if st.session_state.weather is None:
        st.error("⚠️ Please select a location on the map.")
    else:
        temp, hum, rain = st.session_state.weather

        # 1️⃣ ML Crop Recommendation
        X_test = np.array([[N, P, K, temp, hum, ph, rain]])
        probs = model.predict_proba(X_test)[0]
        top = np.argsort(probs)[::-1][:3]

        st.subheader("🌾 ML Recommended Crops")
        for i in top:
            st.write(f"• **{le.inverse_transform([i])[0]}** (confidence {probs[i]:.2f})")

        # 2️⃣ Daily Climate Alert (NEW)
        st.subheader("🚨 Today’s Climate Alert")
        for a in climate_alert(temp, hum, rain):
            st.write("•", a)

        # 3️⃣ Regional Crop Suitability (NEW)
        st.subheader("🌍 Crops Suitable in This Region")
        for c in regional_crops(temp, hum, ph):
            st.write("•", c)

        # Soil type
        st.subheader("🧪 Soil Type")
        if ph < 5.5:
            st.write("Acidic")
        elif ph <= 7.5:
            st.write("Neutral")
        else:
            st.write("Alkaline")

        # Market price
        st.subheader("💰 Market Price (Estimated)")
        price = random.randint(2000, 6000)
        st.metric("Current (₹/quintal)", price)
        st.metric("At Harvest (₹/quintal)", int(price * 1.15))

st.caption("SmartCrop Advisor – Real-time Crop Recommendation System")