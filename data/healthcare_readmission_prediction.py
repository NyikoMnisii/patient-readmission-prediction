import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# Load data
train = pd.read_csv("train_df.csv")
test = pd.read_csv("test_df.csv")
sample_submission = pd.read_csv("sample_submission.csv")


# Feature engineering: Age group (optional)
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


# 🔁 Apply augmentation
train_balanced = simple_random_augment_minority(train, numeric_cols, "readmitted", target_class=1)

print(f"Original data shape: {train.shape}")
print(f"Balanced data shape: {train_balanced.shape}")
print("Class distribution after augmentation:")
print(train_balanced["readmitted"].value_counts())

# Define features and target
features = numeric_cols + categorical_cols
X = train_balanced[features]
y = train_balanced["readmitted"]

# Preprocessing
preprocessor = ColumnTransformer([
    ("onehot", OneHotEncoder(drop='first'), categorical_cols),
    ("scale", StandardScaler(), numeric_cols)
])

X_proc = preprocessor.fit_transform(X)

# Train/validation split
X_train, X_val, y_train, y_val = train_test_split(X_proc, y, test_size=0.2, random_state=42, stratify=y)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_val_pred = model.predict(X_val)
print("\n📊 Validation Performance:")
print(classification_report(y_val, y_val_pred))

ConfusionMatrixDisplay.from_predictions(y_val, y_val_pred)
plt.title("Validation Confusion Matrix")
plt.show()

# Prepare test set
test["age_group"] = test["age"].apply(age_group)
X_test = test[features]
X_test_proc = preprocessor.transform(X_test)

# Predict
test_preds = model.predict(X_test_proc)

# Submission
submission = sample_submission.copy()
submission["readmitted"] = test_preds
submission.to_csv("my_submission_random_aug.csv", index=False)
print("✅ Submission file 'my_submission_random_aug.csv' created.")
