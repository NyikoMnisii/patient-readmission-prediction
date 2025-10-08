"""
Example Usage Script
Demonstrates various ways to use the trained model programmatically.
"""

import joblib
import pandas as pd
import numpy as np
from visuals import (
    plot_feature_importance,
    plot_prediction_confidence,
    get_feature_names_from_preprocessor
)
import matplotlib.pyplot as plt


def load_models():
    """Load the trained model and preprocessor."""
    print("📥 Loading models...")
    model = joblib.load("model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    metadata = joblib.load("model_metadata.pkl")
    print("✅ Models loaded successfully!\n")
    return model, preprocessor, metadata


def predict_single_patient(model, preprocessor, patient_data):
    """
    Make a prediction for a single patient.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    preprocessor : ColumnTransformer
        Fitted preprocessor
    patient_data : dict
        Patient information
    
    Returns:
    --------
    dict : Prediction results
    """
    # Create DataFrame
    df = pd.DataFrame([patient_data])
    
    # Preprocess
    X = preprocessor.transform(df)
    
    # Predict
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    return {
        'prediction': int(prediction),
        'prediction_label': 'Readmitted' if prediction == 1 else 'Not Readmitted',
        'probabilities': {
            'not_readmitted': float(probabilities[0]),
            'readmitted': float(probabilities[1])
        },
        'confidence': float(probabilities[prediction])
    }


def predict_multiple_patients(model, preprocessor, patients_list):
    """
    Make predictions for multiple patients.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    preprocessor : ColumnTransformer
        Fitted preprocessor
    patients_list : list
        List of patient data dictionaries
    
    Returns:
    --------
    list : List of prediction results
    """
    results = []
    
    for patient_data in patients_list:
        result = predict_single_patient(model, preprocessor, patient_data)
        results.append(result)
    
    return results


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


def main():
    """Main demonstration function."""
    print("=" * 70)
    print("  🏥 Healthcare Readmission Prediction - Example Usage")
    print("=" * 70)
    print()
    
    # Load models
    model, preprocessor, metadata = load_models()
    
    # Example 1: Single Patient Prediction
    print("=" * 70)
    print("Example 1: Single Patient Prediction")
    print("=" * 70)
    print()
    
    patient1 = {
        'age': 65,
        'gender': 'M',
        'num_procedures': 3,
        'days_in_hospital': 5,
        'comorbidity_score': 3.5,
        'primary_diagnosis': 'Circulatory',
        'discharge_to': 'Home',
        'age_group': age_to_group(65)
    }
    
    print("Patient Information:")
    for key, value in patient1.items():
        print(f"  {key}: {value}")
    print()
    
    result1 = predict_single_patient(model, preprocessor, patient1)
    
    print("Prediction Results:")
    print(f"  Prediction: {result1['prediction_label']}")
    print(f"  Confidence: {result1['confidence']:.1%}")
    print(f"  Not Readmitted Probability: {result1['probabilities']['not_readmitted']:.1%}")
    print(f"  Readmitted Probability: {result1['probabilities']['readmitted']:.1%}")
    print()
    
    # Example 2: Multiple Patients
    print("=" * 70)
    print("Example 2: Batch Prediction (Multiple Patients)")
    print("=" * 70)
    print()
    
    patients = [
        {
            'age': 45,
            'gender': 'F',
            'num_procedures': 1,
            'days_in_hospital': 2,
            'comorbidity_score': 1.5,
            'primary_diagnosis': 'Respiratory',
            'discharge_to': 'Home',
            'age_group': age_to_group(45)
        },
        {
            'age': 78,
            'gender': 'M',
            'num_procedures': 5,
            'days_in_hospital': 10,
            'comorbidity_score': 6.0,
            'primary_diagnosis': 'Diabetes',
            'discharge_to': 'SNF',
            'age_group': age_to_group(78)
        },
        {
            'age': 32,
            'gender': 'F',
            'num_procedures': 2,
            'days_in_hospital': 3,
            'comorbidity_score': 0.8,
            'primary_diagnosis': 'Injury',
            'discharge_to': 'Home',
            'age_group': age_to_group(32)
        }
    ]
    
    results = predict_multiple_patients(model, preprocessor, patients)
    
    print(f"Processed {len(patients)} patients:\n")
    for i, (patient, result) in enumerate(zip(patients, results), 1):
        print(f"Patient {i}:")
        print(f"  Age: {patient['age']}, Gender: {patient['gender']}, "
              f"Diagnosis: {patient['primary_diagnosis']}")
        print(f"  Prediction: {result['prediction_label']} "
              f"(Confidence: {result['confidence']:.1%})")
        print()
    
    # Example 3: Feature Importance Analysis
    print("=" * 70)
    print("Example 3: Feature Importance Analysis")
    print("=" * 70)
    print()
    
    feature_names = get_feature_names_from_preprocessor(
        preprocessor,
        metadata['numeric_cols'],
        metadata['categorical_cols']
    )
    
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print("Top 10 Most Important Features:")
    print(feature_importance_df.head(10).to_string(index=False))
    print()
    
    # Example 4: Model Statistics
    print("=" * 70)
    print("Example 4: Model Statistics")
    print("=" * 70)
    print()
    
    print(f"Model Type: Random Forest Classifier")
    print(f"Number of Trees: {model.n_estimators}")
    print(f"Number of Features: {model.n_features_in_}")
    print(f"Feature Names: {len(feature_names)}")
    print(f"Training Samples (Original): {metadata['train_original_shape'][0]}")
    print(f"Training Samples (Balanced): {metadata['train_balanced_shape'][0]}")
    print()
    
    print("Class Distribution (Original):")
    for class_label, count in metadata['original_class_dist'].items():
        print(f"  Class {class_label}: {count}")
    print()
    
    print("Class Distribution (Balanced):")
    for class_label, count in metadata['balanced_class_dist'].items():
        print(f"  Class {class_label}: {count}")
    print()
    
    # Example 5: Risk Assessment Categories
    print("=" * 70)
    print("Example 5: Risk Assessment for Different Patient Profiles")
    print("=" * 70)
    print()
    
    profiles = {
        'Low Risk': {
            'age': 35,
            'gender': 'F',
            'num_procedures': 1,
            'days_in_hospital': 2,
            'comorbidity_score': 0.5,
            'primary_diagnosis': 'Injury',
            'discharge_to': 'Home',
            'age_group': 'middle_aged'
        },
        'Medium Risk': {
            'age': 58,
            'gender': 'M',
            'num_procedures': 3,
            'days_in_hospital': 5,
            'comorbidity_score': 3.5,
            'primary_diagnosis': 'Circulatory',
            'discharge_to': 'Home',
            'age_group': 'senior'
        },
        'High Risk': {
            'age': 82,
            'gender': 'M',
            'num_procedures': 7,
            'days_in_hospital': 14,
            'comorbidity_score': 8.5,
            'primary_diagnosis': 'Diabetes',
            'discharge_to': 'SNF',
            'age_group': 'elderly'
        }
    }
    
    for risk_category, patient_profile in profiles.items():
        result = predict_single_patient(model, preprocessor, patient_profile)
        print(f"{risk_category} Profile:")
        print(f"  Age: {patient_profile['age']}, Procedures: {patient_profile['num_procedures']}, "
              f"Days: {patient_profile['days_in_hospital']}")
        print(f"  Prediction: {result['prediction_label']}")
        print(f"  Readmission Probability: {result['probabilities']['readmitted']:.1%}")
        print()
    
    # Example 6: Generate Visualizations
    print("=" * 70)
    print("Example 6: Generating Visualizations")
    print("=" * 70)
    print()
    
    print("Generating feature importance plot...")
    fig1 = plot_feature_importance(model, feature_names, top_n=15)
    plt.savefig("demo_feature_importance.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: demo_feature_importance.png")
    
    print("Generating prediction confidence plot for last patient...")
    last_result = predict_single_patient(model, preprocessor, profiles['High Risk'])
    probs = [last_result['probabilities']['not_readmitted'], 
             last_result['probabilities']['readmitted']]
    fig2 = plot_prediction_confidence(probs, last_result['prediction'])
    plt.savefig("demo_prediction_confidence.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: demo_prediction_confidence.png")
    print()
    
    # Summary
    print("=" * 70)
    print("✅ Examples Completed Successfully!")
    print("=" * 70)
    print()
    print("You can now:")
    print("  1. Use these functions in your own code")
    print("  2. Integrate predictions into your application")
    print("  3. Build custom analysis workflows")
    print("  4. Export results to CSV/database")
    print()
    print("For web interface, run:")
    print("  - Dashboard: streamlit run dashboard_app.py")
    print("  - API: python api_server.py")
    print()


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError:
        print("❌ Error: Model files not found!")
        print("Please run 'python train_and_save_model.py' first to train and save the model.")
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

