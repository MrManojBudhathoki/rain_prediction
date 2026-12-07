# 🌧️ Rain Prediction Australia

Predicts whether it will rain tomorrow in Australian
cities using logistic regression built from scratch.

## How it works
- Trained on 89,000 days of Australian weather data
- Logistic regression with gradient descent from scratch
- Live weather data from Open-Meteo API
- Served via FastAPI
- Simple HTML frontend

## Project structure
rain_prediction/
├── train.py          → trains and saves model
├── model.pkl         → saved model weights
├── app.py            → FastAPI server
├── requirements.txt  → dependencies
├── index.html        → frontend website
└── README.md         → this file

## How to run

### Step 1 - Install dependencies
pip install -r requirements.txt

### Step 2 - Train model
python train.py

### Step 3 - Start API
uvicorn app:app --reload

### Step 4 - Open website
Open index.html in browser

## API endpoints
GET /
Returns: API status

GET /predict?lat=-33.8688&lon=151.2093
Returns: rain prediction with probability

## Tech stack
- Python
- NumPy, Pandas
- FastAPI
- Open-Meteo API
- HTML, CSS, JavaScript
Training requires a separately obtained `weatherAUS.csv` in the project root. The dataset and generated model are excluded from this repository. Run training before starting the API.
