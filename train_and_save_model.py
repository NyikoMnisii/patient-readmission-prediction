"""
Train and Save Model Script
This script replicates the training logic from healthcare_readmission_prediction.py
and saves the trained model and preprocessor for use in dashboard and API.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load data
print("📥 Loading data...")
train = pd.read_csv("data/train_df.csv")
test = pd.read_csv("data/test_df.csv")

# Feature engineering: Age group
def age_group(age):
    if age < 30:
        return 'young'
    elif age < 50:
        return 'middle_aged'
    elif age < 70:
        return 'senior'
    else:
        return 'elderly'

train["age_group"] = train["age"].apply(age_group)
test["age_group"] = test["age"].apply(age_group)

# Define columns
numeric_cols = ["age", "num_procedures", "days_in_hospital", "comorbidity_score"]
categorical_cols = ["gender", "primary_diagnosis", "discharge_to", "age_group"]

# Function: Randomly augment minority class
def simple_random_augment_minority(df, numeric_cols, label_col="readmitted", target_class=1, seed=42):
    np.random.seed(seed)
    
    df_majority = df[df[label_col] != target_class].copy()
    df_minority = df[df[label_col] == target_class].copy()
    
    majority_count = len(df_majority)
    minority_count = len(df_minority)
    
    gap = majority_count - minority_count
    
    if gap <= 0:
        return df  # Already balanced or inverted
    
    # Randomly sample with replacement from minority class
    df_augmented = df_minority.sample(n=gap, replace=True).copy()
    
    # Add noise to numeric columns
    for col in numeric_cols:
        std_dev = df_minority[col].std()
        noise = np.random.normal(0, 0.05 * std_dev, size=gap)  # 5% noise
        df_augmented[col] += noise
    
    df_balanced = pd.concat([df, df_augmented], ignore_index=True)
    return df_balanced

# Apply augmentation
print("🔄 Applying data augmentation...")
train_original = train.copy()  # Keep original for visualization
train_balanced = simple_random_augment_minority(train, numeric_cols, "readmitted", target_class=1)

print(f"Original data shape: {train.shape}")
print(f"Balanced data shape: {train_balanced.shape}")
print("\nClass distribution (original):")
print(train["readmitted"].value_counts())
print("\nClass distribution (after augmentation):")
print(train_balanced["readmitted"].value_counts())

# Define features and target
features = numeric_cols + categorical_cols
X = train_balanced[features]
y = train_balanced["readmitted"]

# Preprocessing
print("\n🔧 Creating preprocessor...")
preprocessor = ColumnTransformer([
    ("onehot", OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols),
    ("scale", StandardScaler(), numeric_cols)
])

X_proc = preprocessor.fit_transform(X)

# Train/validation split
X_train, X_val, y_train, y_val = train_test_split(
    X_proc, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
print("\n🚀 Training Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_val_pred = model.predict(X_val)
print("\n📊 Validation Performance:")
print(classification_report(y_val, y_val_pred))

# Save model and preprocessor
print("\n💾 Saving model and preprocessor...")
joblib.dump(model, "model.pkl")
joblib.dump(preprocessor, "preprocessor.pkl")

# Save metadata for the dashboard/API
metadata = {
    "numeric_cols": numeric_cols,
    "categorical_cols": categorical_cols,
    "features": features,
    "train_original_shape": train_original.shape,
    "train_balanced_shape": train_balanced.shape,
    "original_class_dist": train_original["readmitted"].value_counts().to_dict(),
    "balanced_class_dist": train_balanced["readmitted"].value_counts().to_dict()
}
joblib.dump(metadata, "model_metadata.pkl")

print("\n✅ Model saved as 'model.pkl'")
print("✅ Preprocessor saved as 'preprocessor.pkl'")
print("✅ Metadata saved as 'model_metadata.pkl'")
print("\n🎉 Training complete! You can now run the dashboard and API.")

