# 🏥 Hospital Readmission Risk Predictor

An AI-powered healthcare analytics system that predicts hospital readmission risk using machine learning. This project includes a trained Random Forest model, interactive dashboard, and REST API for real-time predictions.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Model Details](#model-details)
- [Screenshots](#screenshots)
- [Technologies Used](#technologies-used)
- [Contributing](#contributing)
- [License](#license)

## ✨ Features

### 🎯 Core Functionality
- **Machine Learning Model**: Random Forest classifier trained on hospital readmission data
- **Interactive Dashboard**: Streamlit-based web application for predictions
- **REST API**: Flask API for programmatic access
- **Data Augmentation**: Balanced training data using minority class oversampling
- **Feature Engineering**: Age grouping and comprehensive preprocessing

### 📊 Visualizations
- Feature importance analysis
- Class distribution (before/after augmentation)
- Prediction confidence scores
- Confusion matrix
- Patient-level insights

### 🎨 Dashboard Features
- Real-time risk assessment
- Confidence probability distributions
- Model performance metrics
- Data analysis visualizations
- User-friendly interface with modern UI

## 📁 Project Structure

```
PythonProject1/
│
├── data/
│   ├── healthcare_readmission_prediction.py  # Original training script
│   ├── train_df.csv                          # Training data
│   ├── test_df.csv                           # Test data
│   └── sample_submission.csv                 # Submission template
│
├── train_and_save_model.py   # Training script that exports model
├── visuals.py                 # Reusable visualization functions
├── dashboard_app.py           # Streamlit dashboard application
├── api_server.py              # Flask REST API server
├── requirements.txt           # Python dependencies
├── README.md                  # This file
│
├── model.pkl                  # Trained model (generated)
├── preprocessor.pkl           # Fitted preprocessor (generated)
└── model_metadata.pkl         # Training metadata (generated)
```

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- PyCharm IDE (recommended) or any Python IDE

### Step 1: Clone or Navigate to Project Directory

```bash
cd C:\Users\Admin\PycharmProjects\PythonProject1
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# On Windows (Command Prompt):
.\venv\Scripts\activate.bat

# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

## 💻 Usage

### 1️⃣ Train and Save the Model

First, run the training script to generate the model files:

```bash
python train_and_save_model.py
```

This will create:
- `model.pkl` - Trained Random Forest model
- `preprocessor.pkl` - Fitted data preprocessor
- `model_metadata.pkl` - Training statistics and metadata

**Expected Output:**
```
📥 Loading data...
🔄 Applying data augmentation...
Original data shape: (X, Y)
Balanced data shape: (X, Y)
🔧 Creating preprocessor...
🚀 Training Random Forest model...
📊 Validation Performance:
...
💾 Saving model and preprocessor...
✅ Model saved as 'model.pkl'
✅ Preprocessor saved as 'preprocessor.pkl'
✅ Metadata saved as 'model_metadata.pkl'
🎉 Training complete!
```

### 2️⃣ Run the Interactive Dashboard

Launch the Streamlit dashboard:

```bash
streamlit run dashboard_app.py
```

The dashboard will open in your default browser at `http://localhost:8501`

**Features:**
- Enter patient information via sidebar inputs
- Get instant readmission risk predictions
- View confidence scores and probabilities
- Explore feature importance
- Analyze training data distributions

### 3️⃣ Run the REST API

Start the Flask API server:

```bash
python api_server.py
```

The API will be available at `http://127.0.0.1:5000`

**API Endpoints:**
- `GET /` - API documentation
- `GET /health` - Health check
- `GET /model-info` - Model information
- `GET /example` - Example request payload
- `POST /predict` - Single prediction
- `POST /batch-predict` - Batch predictions

### 4️⃣ Generate Visualizations

Create standalone visualizations:

```bash
python visuals.py
```

This generates:
- `feature_importance.png`
- `class_distribution.png`

## 🔌 API Documentation

### Making a Prediction

**Endpoint:** `POST /predict`

**Request Body:**
```json
{
  "age": 65,
  "gender": "M",
  "num_procedures": 3,
  "days_in_hospital": 5,
  "comorbidity_score": 3.5,
  "primary_diagnosis": "Circulatory",
  "discharge_to": "Home"
}
```

**Response:**
```json
{
  "success": true,
  "prediction": 0,
  "prediction_label": "Not Readmitted",
  "confidence": 0.85,
  "probabilities": {
    "not_readmitted": 0.85,
    "readmitted": 0.15
  },
  "risk_level": "Low",
  "recommendation": "Standard follow-up care protocol is sufficient.",
  "patient_data": {...},
  "timestamp": "2025-10-08T12:00:00"
}
```

### Example API Call (Python)

```python
import requests
import json

url = "http://127.0.0.1:5000/predict"

patient_data = {
    "age": 65,
    "gender": "M",
    "num_procedures": 3,
    "days_in_hospital": 5,
    "comorbidity_score": 3.5,
    "primary_diagnosis": "Circulatory",
    "discharge_to": "Home"
}

response = requests.post(url, json=patient_data)
result = response.json()

print(f"Prediction: {result['prediction_label']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Recommendation: {result['recommendation']}")
```

### Example API Call (cURL)

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 65,
    "gender": "M",
    "num_procedures": 3,
    "days_in_hospital": 5,
    "comorbidity_score": 3.5,
    "primary_diagnosis": "Circulatory",
    "discharge_to": "Home"
  }'
```

### Batch Predictions

**Endpoint:** `POST /batch-predict`

```json
{
  "patients": [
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
    }
  ]
}
```

## 🧠 Model Details

### Algorithm
- **Type**: Random Forest Classifier
- **Estimators**: 100 trees
- **Validation Strategy**: 80/20 train-validation split with stratification

### Features

**Numeric Features:**
- Age
- Number of procedures
- Days in hospital
- Comorbidity score

**Categorical Features:**
- Gender (M/F)
- Primary diagnosis (Circulatory, Respiratory, Digestive, Diabetes, Injury, Other)
- Discharge destination (Home, SNF, Rehab, Other)
- Age group (young, middle_aged, senior, elderly)

### Preprocessing
1. **One-Hot Encoding**: Categorical variables (drop first to avoid multicollinearity)
2. **Standardization**: Numeric variables scaled to zero mean and unit variance
3. **Data Augmentation**: Minority class oversampling with 5% noise injection

### Performance
- Balanced training set for improved minority class detection
- Validation metrics available in dashboard
- Feature importance for model interpretability

## 🎨 Screenshots

### Dashboard - Prediction Tab
![Prediction Interface](docs/images/prediction.png)
*Enter patient data and get instant risk assessment*

### Dashboard - Model Insights
![Feature Importance](docs/images/features.png)
*Understand which factors drive predictions*

### Dashboard - Data Analysis
![Class Distribution](docs/images/distribution.png)
*Visualize training data balance*

## 🛠️ Technologies Used

### Machine Learning & Data Science
- **scikit-learn** - Model training and evaluation
- **pandas** - Data manipulation
- **numpy** - Numerical computations
- **joblib** - Model serialization

### Visualization
- **matplotlib** - Static plots
- **seaborn** - Statistical visualizations

### Web Frameworks
- **Streamlit** - Interactive dashboard
- **Flask** - REST API
- **Flask-CORS** - Cross-origin resource sharing

### Development
- **Python 3.8+** - Core language
- **PyCharm** - IDE

## 📊 Use Cases

### Healthcare Providers
- Identify high-risk patients requiring intensive follow-up
- Optimize resource allocation
- Improve patient outcomes
- Reduce readmission rates

### Hospital Administration
- Track readmission trends
- Evaluate intervention effectiveness
- Support data-driven decision making

### Research & Education
- Study factors influencing readmission
- Demonstrate ML in healthcare
- Portfolio/academic projects

## ⚠️ Disclaimer

This tool is designed for **educational and research purposes only**. It should not be used as the sole basis for medical decisions. Always consult with qualified healthcare professionals for patient care decisions.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Areas for Enhancement
- Additional ML models (XGBoost, Neural Networks)
- SHAP/LIME explainability
- Time-series analysis
- Patient clustering
- Mobile app interface

## 📝 License

This project is created for educational purposes. Feel free to use and modify for your learning and portfolio.

## 👨‍💻 Author

Created as an academic portfolio project demonstrating:
- Machine learning model development
- Full-stack development skills
- Data visualization
- API design
- Healthcare analytics

## 📮 Contact

For questions or suggestions, please open an issue in the repository.

---

**Built with ❤️ using Python, Streamlit, and scikit-learn**

*Last Updated: October 2025*

