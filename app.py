from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)
model = joblib.load("readmission_model.pkl")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    return jsonify({"readmission_risk": "High", "recommendation": "Schedule early follow-up"})

if __name__ == '__main__':
    app.run(debug=True)
