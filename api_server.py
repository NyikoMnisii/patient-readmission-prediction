"""
Healthcare Readmission Prediction REST API
Flask-based API for model predictions.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests

# Load models at startup
try:
    model = joblib.load("model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    metadata = joblib.load("model_metadata.pkl")
    print("✅ Models loaded successfully!")
except FileNotFoundError:
    print("⚠️ Model files not found! Please run 'train_and_save_model.py' first.")
    model = None
    preprocessor = None
    metadata = None


def age_to_group(age):
    """Convert age to age group."""
    if age < 30:
        return 'young'
    elif age < 50:
        return 'middle_aged'
    elif age < 70:
        return 'senior'
    else:
        return 'elderly'


def validate_input(data):
    """
    Validate input data.
    
    Parameters:
    -----------
    data : dict
        Input patient data
    
    Returns:
    --------
    tuple : (is_valid, error_message)
    """
    required_fields = [
        'age', 'gender', 'num_procedures', 
        'days_in_hospital', 'comorbidity_score',
        'primary_diagnosis', 'discharge_to'
    ]
    
    # Check required fields
    for field in required_fields:
        if field not in data:
            return False, f"Missing required field: {field}"
    
    # Validate data types and ranges
    try:
        age = int(data['age'])
        if age < 0 or age > 120:
            return False, "Age must be between 0 and 120"
        
        num_procedures = int(data['num_procedures'])
        if num_procedures < 0:
            return False, "Number of procedures must be non-negative"
        
        days_in_hospital = int(data['days_in_hospital'])
        if days_in_hospital < 1:
            return False, "Days in hospital must be at least 1"
        
        comorbidity_score = float(data['comorbidity_score'])
        if comorbidity_score < 0:
            return False, "Comorbidity score must be non-negative"
        
        if data['gender'] not in ['M', 'F']:
            return False, "Gender must be 'M' or 'F'"
        
    except (ValueError, TypeError) as e:
        return False, f"Invalid data type: {str(e)}"
    
    return True, None


@app.route('/')
def home():
    """API home endpoint with documentation."""
    return jsonify({
        "message": "Hospital Readmission Prediction API",
        "version": "1.0.0",
        "status": "active",
        "endpoints": {
            "/": "API documentation (this page)",
            "/health": "Health check endpoint",
            "/predict": "POST - Make a prediction",
            "/model-info": "GET - Model information",
            "/example": "GET - Example request payload"
        },
        "documentation": {
            "predict_endpoint": {
                "method": "POST",
                "url": "/predict",
                "content_type": "application/json",
                "required_fields": [
                    "age", "gender", "num_procedures",
                    "days_in_hospital", "comorbidity_score",
                    "primary_diagnosis", "discharge_to"
                ],
                "example": {
                    "age": 65,
                    "gender": "M",
                    "num_procedures": 3,
                    "days_in_hospital": 5,
                    "comorbidity_score": 3.5,
                    "primary_diagnosis": "Circulatory",
                    "discharge_to": "Home"
                }
            }
        }
    })


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None
    })


@app.route('/model-info')
def model_info():
    """Get model information."""
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    return jsonify({
        "model_type": "Random Forest Classifier",
        "n_estimators": model.n_estimators,
        "n_features": model.n_features_in_,
        "training_samples": metadata['train_balanced_shape'][0] if metadata else "Unknown",
        "numeric_features": metadata['numeric_cols'] if metadata else [],
        "categorical_features": metadata['categorical_cols'] if metadata else [],
        "classes": ["Not Readmitted (0)", "Readmitted (1)"]
    })


@app.route('/example')
def example():
    """Return example request payload."""
    return jsonify({
        "example_request": {
            "age": 65,
            "gender": "M",
            "num_procedures": 3,
            "days_in_hospital": 5,
            "comorbidity_score": 3.5,
            "primary_diagnosis": "Circulatory",
            "discharge_to": "Home"
        },
        "valid_options": {
            "gender": ["M", "F"],
            "primary_diagnosis": ["Circulatory", "Respiratory", "Digestive", "Diabetes", "Injury", "Other"],
            "discharge_to": ["Home", "SNF", "Rehab", "Other"]
        }
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Make a prediction for a patient.
    
    Request Body (JSON):
    {
        "age": 65,
        "gender": "M",
        "num_procedures": 3,
        "days_in_hospital": 5,
        "comorbidity_score": 3.5,
        "primary_diagnosis": "Circulatory",
        "discharge_to": "Home"
    }
    
    Response (JSON):
    {
        "prediction": 0,
        "prediction_label": "Not Readmitted",
        "confidence": 0.85,
        "probabilities": {
            "not_readmitted": 0.85,
            "readmitted": 0.15
        },
        "risk_level": "Low",
        "recommendation": "Standard follow-up care protocol is sufficient."
    }
    """
    # Check if models are loaded
    if model is None or preprocessor is None:
        return jsonify({
            "error": "Models not loaded. Please ensure model files exist."
        }), 500
    
    # Get JSON data
    try:
        data = request.get_json()
    except Exception as e:
        return jsonify({"error": f"Invalid JSON: {str(e)}"}), 400
    
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    # Validate input
    is_valid, error_message = validate_input(data)
    if not is_valid:
        return jsonify({"error": error_message}), 400
    
    try:
        # Prepare patient data
        patient_data = {
            'age': int(data['age']),
            'gender': data['gender'],
            'num_procedures': int(data['num_procedures']),
            'days_in_hospital': int(data['days_in_hospital']),
            'comorbidity_score': float(data['comorbidity_score']),
            'primary_diagnosis': data['primary_diagnosis'],
            'discharge_to': data['discharge_to'],
            'age_group': age_to_group(int(data['age']))
        }
        
        # Create DataFrame
        df = pd.DataFrame([patient_data])
        
        # Preprocess
        X = preprocessor.transform(df)
        
        # Predict
        prediction = int(model.predict(X)[0])
        probabilities = model.predict_proba(X)[0]
        
        # Determine risk level and recommendation
        if prediction == 1:
            risk_level = "High"
            confidence = probabilities[1]
            recommendation = "Schedule early follow-up appointment and implement intensive monitoring plan."
        else:
            risk_level = "Low"
            confidence = probabilities[0]
            recommendation = "Standard follow-up care protocol is sufficient."
        
        # Build response
        response = {
            "success": True,
            "prediction": prediction,
            "prediction_label": "Readmitted" if prediction == 1 else "Not Readmitted",
            "confidence": float(confidence),
            "probabilities": {
                "not_readmitted": float(probabilities[0]),
                "readmitted": float(probabilities[1])
            },
            "risk_level": risk_level,
            "recommendation": recommendation,
            "patient_data": patient_data,
            "timestamp": datetime.now().isoformat()
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({
            "error": f"Prediction failed: {str(e)}"
        }), 500


@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    """
    Make predictions for multiple patients.
    
    Request Body (JSON):
    {
        "patients": [
            {...patient1_data...},
            {...patient2_data...},
            ...
        ]
    }
    """
    # Check if models are loaded
    if model is None or preprocessor is None:
        return jsonify({
            "error": "Models not loaded. Please ensure model files exist."
        }), 500
    
    try:
        data = request.get_json()
    except Exception as e:
        return jsonify({"error": f"Invalid JSON: {str(e)}"}), 400
    
    if not data or 'patients' not in data:
        return jsonify({"error": "No patients data provided"}), 400
    
    patients = data['patients']
    
    if not isinstance(patients, list):
        return jsonify({"error": "Patients must be a list"}), 400
    
    if len(patients) == 0:
        return jsonify({"error": "Patients list is empty"}), 400
    
    if len(patients) > 100:
        return jsonify({"error": "Maximum 100 patients per batch request"}), 400
    
    results = []
    errors = []
    
    for idx, patient_data in enumerate(patients):
        # Validate each patient
        is_valid, error_message = validate_input(patient_data)
        if not is_valid:
            errors.append({
                "patient_index": idx,
                "error": error_message
            })
            continue
        
        try:
            # Prepare patient data
            patient_dict = {
                'age': int(patient_data['age']),
                'gender': patient_data['gender'],
                'num_procedures': int(patient_data['num_procedures']),
                'days_in_hospital': int(patient_data['days_in_hospital']),
                'comorbidity_score': float(patient_data['comorbidity_score']),
                'primary_diagnosis': patient_data['primary_diagnosis'],
                'discharge_to': patient_data['discharge_to'],
                'age_group': age_to_group(int(patient_data['age']))
            }
            
            # Create DataFrame
            df = pd.DataFrame([patient_dict])
            
            # Preprocess and predict
            X = preprocessor.transform(df)
            prediction = int(model.predict(X)[0])
            probabilities = model.predict_proba(X)[0]
            
            results.append({
                "patient_index": idx,
                "prediction": prediction,
                "prediction_label": "Readmitted" if prediction == 1 else "Not Readmitted",
                "confidence": float(probabilities[prediction]),
                "probabilities": {
                    "not_readmitted": float(probabilities[0]),
                    "readmitted": float(probabilities[1])
                }
            })
            
        except Exception as e:
            errors.append({
                "patient_index": idx,
                "error": str(e)
            })
    
    return jsonify({
        "success": True,
        "total_patients": len(patients),
        "successful_predictions": len(results),
        "failed_predictions": len(errors),
        "results": results,
        "errors": errors if errors else None,
        "timestamp": datetime.now().isoformat()
    }), 200


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🏥 Hospital Readmission Prediction API")
    print("="*60)
    print("🚀 Starting server...")
    print("📍 API will be available at: http://127.0.0.1:5000")
    print("📖 Documentation: http://127.0.0.1:5000/")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)

