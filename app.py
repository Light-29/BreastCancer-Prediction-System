import os
import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# --- Load the Model and Scaler ---
# We use os.path to ensure the app finds the files regardless of the OS
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'model', 'breast_cancer_model.pkl')
scaler_path = os.path.join(BASE_DIR, 'model', 'scaler.pkl')

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
except FileNotFoundError:
    print("Error: Model or Scaler file not found! Ensure they are in the /model/ folder.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Get data from the HTML form
        # The names must match the 'name' attribute in your index.html input tags
        features = [
            float(request.form['radius_mean']),
            float(request.form['texture_mean']),
            float(request.form['perimeter_mean']),
            float(request.form['area_mean']),
            float(request.form['smoothness_mean'])
        ]
        
        # 2. Convert to numpy array and reshape for the model
        final_features = np.array([features])
        
        # 3. Scale the input (Crucial if your model was trained on scaled data)
        scaled_features = scaler.transform(final_features)
        
        # 4. Prediction
        prediction = model.predict(scaled_features)
        
        # 5. Map 0/1 back to Benign/Malignant
        # Note: Check your label encoding; usually 0=Malignant, 1=Benign
        result = "Benign" if prediction[0] == 1 else "Malignant"
        
        return render_template('index.html', 
                               prediction_text=f'Diagnosis: {result}')

    except Exception as e:
        return render_template('index.html', 
                               prediction_text=f'Error in calculation: {str(e)}')

if __name__ == "__main__":
    # Use port 5000 for local testing
    app.run(debug=True)