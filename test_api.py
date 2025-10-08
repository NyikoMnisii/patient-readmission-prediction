"""
API Testing Script
Demonstrates how to use the Healthcare Readmission Prediction API.
"""

import requests
import json
from time import sleep

# API base URL
BASE_URL = "http://127.0.0.1:5000"


def print_section(title):
    """Print a formatted section header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70 + "\n")


def test_health_check():
    """Test the health check endpoint."""
    print_section("1️⃣ Testing Health Check")
    
    try:
        response = requests.get(f"{BASE_URL}/health")
        data = response.json()
        
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(data, indent=2)}")
        
        if data.get('status') == 'healthy':
            print("✅ API is healthy and ready!")
        else:
            print("⚠️ API health check failed")
            
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to API. Is the server running?")
        print("   Run: python api_server.py")
        return False
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False
    
    return True


def test_model_info():
    """Test the model info endpoint."""
    print_section("2️⃣ Testing Model Info")
    
    try:
        response = requests.get(f"{BASE_URL}/model-info")
        data = response.json()
        
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(data, indent=2)}")
        print("✅ Model info retrieved successfully!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def test_example_endpoint():
    """Test the example endpoint."""
    print_section("3️⃣ Testing Example Endpoint")
    
    try:
        response = requests.get(f"{BASE_URL}/example")
        data = response.json()
        
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(data, indent=2)}")
        print("✅ Example payload retrieved successfully!")
        
        return data.get('example_request')
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return None


def test_single_prediction(patient_data):
    """Test a single prediction."""
    print_section("4️⃣ Testing Single Prediction")
    
    print("Patient Data:")
    print(json.dumps(patient_data, indent=2))
    print()
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            json=patient_data,
            headers={'Content-Type': 'application/json'}
        )
        
        data = response.json()
        
        print(f"Status Code: {response.status_code}")
        print(f"\nResponse: {json.dumps(data, indent=2)}")
        
        if response.status_code == 200 and data.get('success'):
            print("\n" + "─" * 70)
            print(f"🏥 PREDICTION RESULT")
            print("─" * 70)
            print(f"Prediction: {data['prediction_label']}")
            print(f"Confidence: {data['confidence']:.1%}")
            print(f"Risk Level: {data['risk_level']}")
            print(f"Not Readmitted Prob: {data['probabilities']['not_readmitted']:.1%}")
            print(f"Readmitted Prob: {data['probabilities']['readmitted']:.1%}")
            print(f"\n💡 Recommendation: {data['recommendation']}")
            print("─" * 70)
            print("✅ Prediction successful!")
        else:
            print(f"⚠️ Prediction failed: {data.get('error', 'Unknown error')}")
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def test_batch_prediction():
    """Test batch predictions."""
    print_section("5️⃣ Testing Batch Prediction")
    
    patients = [
        {
            "age": 65,
            "gender": "M",
            "num_procedures": 3,
            "days_in_hospital": 5,
            "comorbidity_score": 3.5,
            "primary_diagnosis": "Circulatory",
            "discharge_to": "Home"
        },
        {
            "age": 45,
            "gender": "F",
            "num_procedures": 1,
            "days_in_hospital": 2,
            "comorbidity_score": 1.5,
            "primary_diagnosis": "Respiratory",
            "discharge_to": "Home"
        },
        {
            "age": 78,
            "gender": "M",
            "num_procedures": 5,
            "days_in_hospital": 10,
            "comorbidity_score": 6.0,
            "primary_diagnosis": "Diabetes",
            "discharge_to": "SNF"
        }
    ]
    
    print(f"Sending {len(patients)} patients for batch prediction...")
    print()
    
    try:
        response = requests.post(
            f"{BASE_URL}/batch-predict",
            json={"patients": patients},
            headers={'Content-Type': 'application/json'}
        )
        
        data = response.json()
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            print(f"\nTotal Patients: {data['total_patients']}")
            print(f"Successful: {data['successful_predictions']}")
            print(f"Failed: {data['failed_predictions']}")
            
            print("\n" + "─" * 70)
            print("BATCH PREDICTION RESULTS")
            print("─" * 70)
            
            for result in data['results']:
                idx = result['patient_index']
                patient = patients[idx]
                print(f"\nPatient {idx + 1}:")
                print(f"  Age: {patient['age']}, Gender: {patient['gender']}")
                print(f"  Prediction: {result['prediction_label']}")
                print(f"  Confidence: {result['confidence']:.1%}")
                print(f"  Probabilities: Not Readmitted={result['probabilities']['not_readmitted']:.1%}, "
                      f"Readmitted={result['probabilities']['readmitted']:.1%}")
            
            print("─" * 70)
            print("✅ Batch prediction successful!")
        else:
            print(f"⚠️ Batch prediction failed: {data.get('error', 'Unknown error')}")
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def test_invalid_input():
    """Test API with invalid input."""
    print_section("6️⃣ Testing Invalid Input Handling")
    
    # Test with missing field
    invalid_data = {
        "age": 65,
        "gender": "M"
        # Missing other required fields
    }
    
    print("Testing with missing fields:")
    print(json.dumps(invalid_data, indent=2))
    print()
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            json=invalid_data,
            headers={'Content-Type': 'application/json'}
        )
        
        data = response.json()
        
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(data, indent=2)}")
        
        if response.status_code == 400:
            print("✅ API correctly rejected invalid input!")
        else:
            print("⚠️ Unexpected response to invalid input")
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def test_high_risk_patient():
    """Test with a high-risk patient profile."""
    print_section("7️⃣ Testing High-Risk Patient Profile")
    
    high_risk_patient = {
        "age": 82,
        "gender": "M",
        "num_procedures": 7,
        "days_in_hospital": 14,
        "comorbidity_score": 8.5,
        "primary_diagnosis": "Diabetes",
        "discharge_to": "SNF"
    }
    
    print("High-Risk Patient Profile:")
    print(json.dumps(high_risk_patient, indent=2))
    print()
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            json=high_risk_patient,
            headers={'Content-Type': 'application/json'}
        )
        
        data = response.json()
        
        if response.status_code == 200 and data.get('success'):
            print(f"Prediction: {data['prediction_label']}")
            print(f"Risk Level: {data['risk_level']}")
            print(f"Confidence: {data['confidence']:.1%}")
            print(f"Readmitted Probability: {data['probabilities']['readmitted']:.1%}")
            print(f"\n💡 {data['recommendation']}")
            print("\n✅ High-risk profile processed successfully!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def test_low_risk_patient():
    """Test with a low-risk patient profile."""
    print_section("8️⃣ Testing Low-Risk Patient Profile")
    
    low_risk_patient = {
        "age": 35,
        "gender": "F",
        "num_procedures": 1,
        "days_in_hospital": 2,
        "comorbidity_score": 0.5,
        "primary_diagnosis": "Injury",
        "discharge_to": "Home"
    }
    
    print("Low-Risk Patient Profile:")
    print(json.dumps(low_risk_patient, indent=2))
    print()
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            json=low_risk_patient,
            headers={'Content-Type': 'application/json'}
        )
        
        data = response.json()
        
        if response.status_code == 200 and data.get('success'):
            print(f"Prediction: {data['prediction_label']}")
            print(f"Risk Level: {data['risk_level']}")
            print(f"Confidence: {data['confidence']:.1%}")
            print(f"Not Readmitted Probability: {data['probabilities']['not_readmitted']:.1%}")
            print(f"\n💡 {data['recommendation']}")
            print("\n✅ Low-risk profile processed successfully!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def main():
    """Run all API tests."""
    print("\n" + "=" * 70)
    print("  🏥 HOSPITAL READMISSION PREDICTION API - TEST SUITE")
    print("=" * 70)
    print("\n⚙️  Testing API at:", BASE_URL)
    print("📝 Make sure the API server is running: python api_server.py\n")
    
    sleep(1)
    
    # Test health check first
    if not test_health_check():
        print("\n❌ API is not available. Please start the server and try again.")
        return
    
    sleep(0.5)
    
    # Run other tests
    test_model_info()
    sleep(0.5)
    
    example_patient = test_example_endpoint()
    sleep(0.5)
    
    if example_patient:
        test_single_prediction(example_patient)
        sleep(0.5)
    
    test_batch_prediction()
    sleep(0.5)
    
    test_invalid_input()
    sleep(0.5)
    
    test_high_risk_patient()
    sleep(0.5)
    
    test_low_risk_patient()
    
    # Summary
    print_section("✅ TEST SUITE COMPLETE")
    print("All API endpoints have been tested!")
    print("\n📊 You can now use the API in your applications.")
    print("📖 See README.md for more examples and documentation.")
    print()


if __name__ == "__main__":
    main()

