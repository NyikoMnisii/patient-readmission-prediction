# Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load the dataset
df = pd.read_csv('train_df.csv')  # Assuming it's already loaded properly

# Quick look
print("First 5 rows:\n", df.head())
print("\nMissing values:\n", df.isnull().sum())

# Step 1: Drop rows with missing values
df.dropna(inplace=True)

# Step 2: Encode categorical variables

# Gender: Male = 0, Female = 1
df['gender'] = df['gender'].map({'Male': 0, 'Female': 1})

# Simplify primary_diagnosis (group less frequent values into 'Other')
top_diagnoses = ['Heart Disease', 'Diabetes', 'Kidney Disease', 'COPD']
df['primary_diagnosis'] = df['primary_diagnosis'].apply(lambda x: x if x in top_diagnoses else 'Other')
df = pd.get_dummies(df, columns=['primary_diagnosis'], drop_first=True)

# One-hot encode discharge_to
df = pd.get_dummies(df, columns=['discharge_to'], drop_first=True)

# Step 3: Feature/Target split
X = df.drop('readmitted', axis=1)
y = df['readmitted']

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Step 5: Feature scaling (standardization)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert scaled arrays back to DataFrames
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

# Combine with targets (if needed for model input later)
# You can access them as needed: X_train_scaled, X_test_scaled, y_train, y_test

print("\n✅ Preprocessing complete (no files saved).")
print("🔹 X_train_scaled shape:", X_train_scaled.shape)
print("🔹 X_test_scaled shape:", X_test_scaled.shape)
