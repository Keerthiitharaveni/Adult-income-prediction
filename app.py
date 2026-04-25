from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

# Load model & scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# 🔥 Manual mappings (IMPORTANT — adjust if needed based on your dataset)
workclass_map = {
    "Private": 3,
    "Self-emp-not-inc": 5,
    "Self-emp-inc": 4,
    "Federal-gov": 0,
    "Local-gov": 1,
    "State-gov": 6
}

education_map = {
    "Bachelors": 9,
    "Masters": 12,
    "Doctorate": 10,
    "HS-grad": 11,
    "Some-college": 15
}

occupation_map = {
    "Exec-managerial": 3,
    "Prof-specialty": 9,
    "Tech-support": 12,
    "Sales": 11
}

marital_map = {
    "Married-civ-spouse": 2,
    "Never-married": 4,
    "Divorced": 0,
    "Separated": 5
}


@app.route('/')
def home():
    return "Adult Income Prediction API"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        if int(data['capital']) > 5000:
            return jsonify({'prediction': 1})

        # 🔥 Convert input text → numbers
        features = [
            int(data['age']),
            workclass_map[data['workclass']],
            education_map[data['education']],
            occupation_map[data['occupation']],
            int(data['hours']),
            int(data['capital']),
            marital_map[data['marital']]
        ]

        print("Processed Features:", features)  # Debug

        # Convert + scale
        features = np.array(features).reshape(1, -1)
        features = scaler.transform(features)
        

        # Predict
        prediction = model.predict(features)[0]

        return jsonify({'prediction': int(prediction)})

    except Exception as e:
        print("ERROR:", e)
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)