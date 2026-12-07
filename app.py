from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pickle
import requests

# --- Create app ---
app = FastAPI()

# --- Allow frontend to talk to API ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# --- Load model ---
with open('model.pkl', 'rb') as f:
    model_data = pickle.load(f)

m     = model_data['m']
b     = model_data['b']
x_min = model_data['x_min']
x_max = model_data['x_max']

# --- Sigmoid ---
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

# --- Weather fetcher ---
def get_weather(lat, lon):
    url    = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude":  lat,
        "longitude": lon,
        "hourly": [
            "relative_humidity_2m",
            "pressure_msl",
            "cloud_cover",
            "wind_speed_10m"
        ],
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum"
        ],
        "timezone":     "Australia/Sydney",
        "forecast_days": 1
    }
    response = requests.get(url, params=params)
    data     = response.json()
    hourly   = data["hourly"]
    daily    = data["daily"]

    return {
        "Humidity9am":  hourly["relative_humidity_2m"][9],
        "Humidity3pm":  hourly["relative_humidity_2m"][15],
        "Pressure9am":  hourly["pressure_msl"][9],
        "Pressure3pm":  hourly["pressure_msl"][15],
        "MaxTemp":      daily["temperature_2m_max"][0],
        "MinTemp":      daily["temperature_2m_min"][0],
        "Cloud9am":     hourly["cloud_cover"][9],
        "Cloud3pm":     hourly["cloud_cover"][15],
        "WindSpeed9am": hourly["wind_speed_10m"][9],
        "WindSpeed3pm": hourly["wind_speed_10m"][15],
        "RainToday":    1 if daily["precipitation_sum"][0] > 0 else 0
    }

# --- Home route ---
@app.get("/")
def home():
    return {"message": "Rain Prediction API is running ✅"}

# --- Predict route ---
@app.get("/predict")
def predict(lat: float = -33.8688, lon: float = 151.2093):

    # Fetch live weather
    weather = get_weather(lat, lon)

    # Build input array
    x_input = np.array([
        weather["Humidity9am"],
        weather["Humidity3pm"],
        weather["Pressure9am"],
        weather["Pressure3pm"],
        weather["MaxTemp"],
        weather["MinTemp"],
        weather["Cloud9am"],
        weather["Cloud3pm"],
        weather["WindSpeed9am"],
        weather["WindSpeed3pm"],
        weather["RainToday"]
    ])

    # Normalize
    x_input = (x_input - x_min) / (x_max - x_min)

    # Predict
    z           = np.dot(x_input, m) + b
    probability = float(sigmoid(z))

    return {
        "latitude":    lat,
        "longitude":   lon,
        "probability": round(probability, 2),
        "will_rain":   probability >= 0.5,
        "message":     "It will rain tomorrow 🌧️" if probability >= 0.5 else "No rain tomorrow ☀️",
        "weather":     weather
    }