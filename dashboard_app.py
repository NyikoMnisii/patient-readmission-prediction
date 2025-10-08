"""
Healthcare Readmission Prediction Dashboard
Interactive Streamlit app for predicting hospital readmission risk.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from visuals import (
    plot_feature_importance, 
    plot_class_distribution,
    plot_prediction_confidence,
    get_feature_names_from_preprocessor
)

# Page configuration
st.set_page_config(
    page_title="Hospital Readmission Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        text-align: center;
        padding-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .high-risk {
        background-color: #ffebee;
        border: 3px solid #f44336;
        color: #c62828;
    }
    .low-risk {
        background-color: #e8f5e9;
        border: 3px solid #4caf50;
        color: #2e7d32;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load trained model, preprocessor, and metadata."""
    try:
        model = joblib.load("model.pkl")
        preprocessor = joblib.load("preprocessor.pkl")
        metadata = joblib.load("model_metadata.pkl")
        return model, preprocessor, metadata
    except FileNotFoundError:
        st.error("⚠️ Model files not found! Please run 'train_and_save_model.py' first.")
        st.stop()


def predict_readmission(patient_data, model, preprocessor):
    """
    Make a prediction for a patient.
    
    Parameters:
    -----------
    patient_data : dict
        Patient information
    model : sklearn model
        Trained model
    preprocessor : ColumnTransformer
        Fitted preprocessor
    
    Returns:
    --------
    tuple : (prediction, probabilities)
    """
    # Create DataFrame
    df = pd.DataFrame([patient_data])
    
    # Preprocess
    X = preprocessor.transform(df)
    
    # Predict
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    return prediction, probabilities


def main():
    # Header
    st.markdown('<div class="main-header">🏥 Hospital Readmission Risk Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Healthcare Analytics Dashboard</div>', unsafe_allow_html=True)
    
    # Load models
    model, preprocessor, metadata = load_models()
    
    # Sidebar - Patient Input
    st.sidebar.header("📋 Patient Information")
    st.sidebar.markdown("Enter patient details below:")
    
    # Age
    age = st.sidebar.slider("Age", min_value=18, max_value=100, value=55, step=1)
    
    # Gender
    gender = st.sidebar.selectbox("Gender", options=["M", "F"])
    
    # Numeric inputs
    num_procedures = st.sidebar.number_input(
        "Number of Procedures", 
        min_value=0, 
        max_value=20, 
        value=3,
        help="Number of medical procedures performed during hospital stay"
    )
    
    days_in_hospital = st.sidebar.number_input(
        "Days in Hospital", 
        min_value=1, 
        max_value=30, 
        value=5,
        help="Length of hospital stay in days"
    )
    
    comorbidity_score = st.sidebar.slider(
        "Comorbidity Score", 
        min_value=0.0, 
        max_value=10.0, 
        value=2.5, 
        step=0.1,
        help="Score indicating the presence of multiple health conditions"
    )
    
    # Primary diagnosis
    primary_diagnosis = st.sidebar.selectbox(
        "Primary Diagnosis",
        options=["Circulatory", "Respiratory", "Digestive", "Diabetes", "Injury", "Other"]
    )
    
    # Discharge destination
    discharge_to = st.sidebar.selectbox(
        "Discharge Destination",
        options=["Home", "SNF", "Rehab", "Other"]
    )
    
    # Age group (calculated)
    if age < 30:
        age_group = 'young'
    elif age < 50:
        age_group = 'middle_aged'
    elif age < 70:
        age_group = 'senior'
    else:
        age_group = 'elderly'
    
    # Predict button
    predict_button = st.sidebar.button("🔮 Predict Readmission Risk", use_container_width=True)
    
    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs(["🎯 Prediction", "📊 Model Insights", "📈 Data Analysis", "ℹ️ About"])
    
    with tab1:
        st.header("Patient Risk Assessment")
        
        if predict_button:
            # Prepare patient data
            patient_data = {
                'age': age,
                'gender': gender,
                'num_procedures': num_procedures,
                'days_in_hospital': days_in_hospital,
                'comorbidity_score': comorbidity_score,
                'primary_diagnosis': primary_diagnosis,
                'discharge_to': discharge_to,
                'age_group': age_group
            }
            
            # Make prediction
            with st.spinner("Analyzing patient data..."):
                prediction, probabilities = predict_readmission(patient_data, model, preprocessor)
            
            # Display results
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col2:
                if prediction == 1:
                    st.markdown(
                        '<div class="prediction-box high-risk">⚠️ HIGH RISK OF READMISSION</div>',
                        unsafe_allow_html=True
                    )
                    st.error("**Recommendation:** Schedule early follow-up appointment and implement intensive monitoring plan.")
                else:
                    st.markdown(
                        '<div class="prediction-box low-risk">✅ LOW RISK OF READMISSION</div>',
                        unsafe_allow_html=True
                    )
                    st.success("**Recommendation:** Standard follow-up care protocol is sufficient.")
            
            # Confidence metrics
            st.subheader("📊 Prediction Confidence")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(
                    label="Not Readmitted Probability",
                    value=f"{probabilities[0]:.1%}",
                    delta=None
                )
            
            with col2:
                st.metric(
                    label="Readmitted Probability",
                    value=f"{probabilities[1]:.1%}",
                    delta=None
                )
            
            # Confidence chart
            fig = plot_prediction_confidence(probabilities, prediction)
            st.pyplot(fig)
            plt.close()
            
            # Patient summary
            st.subheader("👤 Patient Summary")
            summary_df = pd.DataFrame({
                'Feature': list(patient_data.keys()),
                'Value': list(patient_data.values())
            })
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
            
        else:
            st.info("👈 Enter patient information in the sidebar and click 'Predict Readmission Risk' to see results.")
            
            # Show sample prediction
            st.subheader("📝 Sample Prediction")
            st.markdown("""
            This dashboard uses a **Random Forest** machine learning model trained on hospital readmission data.
            
            **How it works:**
            1. Enter patient information in the sidebar
            2. Click the prediction button
            3. View the risk assessment and recommendations
            4. Explore model insights and visualizations
            """)
    
    with tab2:
        st.header("Model Insights & Feature Importance")
        
        st.markdown("""
        Understanding which factors contribute most to readmission risk helps healthcare providers
        make informed decisions about patient care and resource allocation.
        """)
        
        # Get feature names
        feature_names = get_feature_names_from_preprocessor(
            preprocessor,
            metadata['numeric_cols'],
            metadata['categorical_cols']
        )
        
        # Feature importance
        st.subheader("🎯 Top Features Influencing Predictions")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = plot_feature_importance(model, feature_names, top_n=15)
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.markdown("""
            ### Key Insights
            
            The chart shows which features have the most influence on the model's predictions.
            
            **Common important factors:**
            - Number of procedures
            - Days in hospital
            - Comorbidity score
            - Age and age group
            - Primary diagnosis type
            
            Higher importance means the feature has more influence on predicting readmission risk.
            """)
        
        # Model performance metrics
        st.subheader("📈 Model Performance")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Model Type", "Random Forest")
        
        with col2:
            st.metric("Estimators", "100")
        
        with col3:
            st.metric("Training Samples", f"{metadata['train_balanced_shape'][0]:,}")
        
        with col4:
            st.metric("Features", f"{len(feature_names)}")
    
    with tab3:
        st.header("Data Analysis & Distribution")
        
        st.markdown("""
        This section shows how the training data was balanced using augmentation techniques
        to improve model performance on minority class predictions.
        """)
        
        # Class distribution
        st.subheader("📊 Class Distribution")
        
        fig = plot_class_distribution(
            metadata['original_class_dist'],
            metadata['balanced_class_dist']
        )
        st.pyplot(fig)
        plt.close()
        
        # Statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Original Dataset")
            original_total = sum(metadata['original_class_dist'].values())
            readmitted_orig = metadata['original_class_dist'].get(1, 0)
            st.metric("Total Samples", f"{original_total:,}")
            st.metric("Readmitted Cases", f"{readmitted_orig:,}")
            st.metric("Imbalance Ratio", f"{readmitted_orig/original_total:.1%}")
        
        with col2:
            st.markdown("### Balanced Dataset")
            balanced_total = sum(metadata['balanced_class_dist'].values())
            readmitted_bal = metadata['balanced_class_dist'].get(1, 0)
            st.metric("Total Samples", f"{balanced_total:,}")
            st.metric("Readmitted Cases", f"{readmitted_bal:,}")
            st.metric("Balance Ratio", f"{readmitted_bal/balanced_total:.1%}")
        
        st.info("""
        **Data Augmentation Technique:** Random oversampling with noise injection
        
        The minority class (readmitted patients) was augmented by creating synthetic samples
        with small random variations to balance the dataset and improve model performance.
        """)
    
    with tab4:
        st.header("About This Dashboard")
        
        st.markdown("""
        ### 🏥 Hospital Readmission Risk Predictor
        
        This interactive dashboard provides AI-powered predictions for hospital readmission risk
        based on patient characteristics and medical history.
        
        ### 🎯 Purpose
        
        Hospital readmissions are costly and often preventable. This tool helps:
        - Identify high-risk patients for early intervention
        - Optimize resource allocation
        - Improve patient outcomes
        - Reduce healthcare costs
        
        ### 🤖 Machine Learning Model
        
        - **Algorithm:** Random Forest Classifier
        - **Features:** Patient demographics, medical history, hospital stay details
        - **Training:** Balanced dataset with augmentation
        - **Preprocessing:** One-hot encoding + standardization
        
        ### 📊 Key Features
        
        1. **Real-time Predictions:** Instant risk assessment
        2. **Confidence Scores:** Probability distributions for transparency
        3. **Feature Importance:** Understanding model decisions
        4. **Data Insights:** Visualizations of training data
        
        ### 👨‍💻 Technical Stack
        
        - **Frontend:** Streamlit
        - **ML Framework:** scikit-learn
        - **Visualization:** matplotlib, seaborn
        - **Model Persistence:** joblib
        
        ### 📝 Usage Instructions
        
        1. Enter patient information in the left sidebar
        2. Click "Predict Readmission Risk"
        3. Review the risk assessment and recommendations
        4. Explore model insights and data analysis
        
        ### ⚠️ Disclaimer
        
        This tool is for educational and research purposes only. It should not be used as the sole
        basis for medical decisions. Always consult with qualified healthcare professionals.
        
        ---
        
        **Version:** 1.0.0  
        **Last Updated:** October 2025  
        **Model Framework:** scikit-learn Random Forest
        """)
        
        st.success("🎓 Built for academic and portfolio demonstration")


if __name__ == "__main__":
    main()

