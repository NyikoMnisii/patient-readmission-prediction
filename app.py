from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)
model = joblib.load("readmission_model.pkl")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json  # e.g., patient data
    # Preprocess like before...
    # X_input = preprocess(data)
    # pred = model.predict(X_input)
    # For demo, return dummy value:
    return jsonify({"readmission_risk": "High", "recommendation": "Schedule early follow-up"})

if __name__ == '__main__':
    app.run(debug=True)
