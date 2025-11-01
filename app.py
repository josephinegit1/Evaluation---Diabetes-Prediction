from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load('diabetes_model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get user input
        features = [float(x) for x in request.form.values()]
        scaled_features = scaler.transform([features])
        prediction = model.predict(scaled_features)[0]
        result = 'Diabetic' if prediction == 1 else 'Not Diabetic'
        return render_template('index.html', prediction_text=f'Patient is likely {result}.')
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {e}')

if __name__ == "__main__":
    app.run(debug=True)
