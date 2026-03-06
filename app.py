from flask import Flask, render_template, request
import joblib
import pandas as pd
from datetime import datetime

app = Flask(__name__)

# ---------------- Load model and encoders ----------------
reg_model = joblib.load("model.pkl")
encoders = joblib.load("encoders.pkl")

# ---------------- Prepare state-area mapping ----------------
# Make sure your CSV has 'state' and 'area' columns
df = pd.read_csv("aqi.csv")  # replace with your actual CSV

state_area_map = {}
for state in df['state'].unique():
    areas = df[df['state'] == state]['area'].unique().tolist()
    state_area_map[state] = areas

# ---------------- Routes ----------------
@app.route('/')
def home():
    return render_template(
        "index.html",
        states=sorted(encoders['state'].classes_),
        areas=sorted(encoders['area'].classes_),
        pollutants=sorted(encoders['pollutant'].classes_),
        state_area_map=state_area_map
    )

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        state_val = request.form.get('state')
        area_val = request.form.get('area')
        pollutant_val = request.form.get('pollutant')
        date_str = request.form.get('date')

        # Convert date
        dt = datetime.strptime(date_str, '%Y-%m-%d')

        # Encode categorical values
        state_enc = encoders['state'].transform([state_val])[0]
        area_enc = encoders['area'].transform([area_val])[0]
        poll_enc = encoders['pollutant'].transform([pollutant_val])[0]

        # Create input DataFrame (without number_of_monitoring_stations)
        input_df = pd.DataFrame([[
            state_enc,
            area_enc,
            poll_enc,
            dt.year,
            dt.month,
            dt.day
        ]], columns=[
            'state_encoded',
            'area_encoded',
            'pollutant_encoded',
            'year',
            'month',
            'day'
        ])

        # Predict AQI
        prediction = reg_model.predict(input_df)[0]

        # Determine AQI Category
        if prediction <= 50:
            status = "Good"
        elif prediction <= 100:
            status = "Satisfactory"
        elif prediction <= 200:
            status = "Moderate"
        elif prediction <= 300:
            status = "Poor"
        elif prediction <= 400:
            status = "Very Poor"
        else:
            status = "Severe"

        return render_template(
            "index.html",
            prediction_text=f"Predicted AQI: {prediction:.2f}",
            status_text=f"Category: {status}",
            states=sorted(encoders['state'].classes_),
            areas=sorted(encoders['area'].classes_),
            pollutants=sorted(encoders['pollutant'].classes_),
            state_area_map=state_area_map
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}",
            states=sorted(encoders['state'].classes_),
            areas=sorted(encoders['area'].classes_),
            pollutants=sorted(encoders['pollutant'].classes_),
            state_area_map=state_area_map
        )


if __name__ == "__main__":
    app.run(debug=True)