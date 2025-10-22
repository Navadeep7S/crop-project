from flask import Flask, request, render_template
import numpy as np
import pickle

app = Flask(__name__)

# Load only the crop model
try:
    crop_model = pickle.load(open('Models/crop_model.pkl', 'rb'))
except Exception as e:
    print(f"Error loading crop model: {e}")
    crop_model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST' and crop_model:
        try:
            N = float(request.form['N'])
            P = float(request.form['P'])
            K = float(request.form['K'])
            temperature = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            ph = float(request.form['ph'])
            rainfall = float(request.form['rainfall'])

            # Prepare features for prediction
            features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
            predicted_crop_name = crop_model.predict(features)[0]

            return render_template('result.html', crop=predicted_crop_name)
        except Exception as e:
            return f"Error during prediction: {e}", 500
    else:
        return "Model not loaded or invalid request", 500

if __name__ == '__main__':
    app.run(debug=True)
