# Visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns

from Data_cleaning import df

# Set Seaborn style
sns.set(style="whitegrid")

# Assuming df is the cleaned DataFrame from memory (not loaded from CSV)

### 1. Target Variable Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='readmitted', data=df, palette='Set2')
plt.title("Readmission Distribution (0 = No, 1 = Yes)")
plt.xlabel("Readmitted")
plt.ylabel("Number of Patients")
plt.tight_layout()
plt.show()

### 2. Age Distribution by Readmission (Standardized)
if 'age' in df.columns:
    plt.figure(figsize=(8, 5))
    sns.boxplot(x='readmitted', y='age', data=df, palette='Set3')
    plt.title("Standardized Age vs Readmission")
    plt.xlabel("Readmitted")
    plt.ylabel("Standardized Age")
    plt.tight_layout()
    plt.show()
else:
    print("⚠️ 'age' column not found.")

### 3. Diagnosis vs Readmission (Reconstructed from one-hot)
diagnosis_cols = [col for col in df.columns if col.startswith("primary_diagnosis_")]
if diagnosis_cols:
    df['diagnosis'] = df[diagnosis_cols].idxmax(axis=1).str.replace("primary_diagnosis_", "", regex=False)

    plt.figure(figsize=(10, 5))
    sns.countplot(x='diagnosis', hue='readmitted', data=df, palette='Pastel1')
    plt.title("Primary Diagnosis vs Readmission")
    plt.xlabel("Primary Diagnosis")
    plt.ylabel("Patient Count")
    plt.xticks(rotation=45)
    plt.legend(title="Readmitted")
    plt.tight_layout()
    plt.show()
else:
    print("⚠️ No one-hot encoded 'primary_diagnosis_' columns found.")

### 4. Discharge Destination vs Readmission (Reconstructed from one-hot)
discharge_cols = [col for col in df.columns if col.startswith("discharge_to_")]
if discharge_cols:
    df['discharge'] = df[discharge_cols].idxmax(axis=1).str.replace("discharge_to_", "", regex=False)

    plt.figure(figsize=(10, 5))
    sns.countplot(x='discharge', hue='readmitted', data=df, palette='Set1')
    plt.title("Discharge Destination vs Readmission")
    plt.xlabel("Discharge To")
    plt.ylabel("Patient Count")
    plt.xticks(rotation=45)
    plt.legend(title="Readmitted")
    plt.tight_layout()
    plt.show()
else:
    print("⚠️ No one-hot encoded 'discharge_to_' columns found.")

### 5. Correlation Heatmap
numeric_cols = ['age', 'num_procedures', 'days_in_hospital', 'comorbidity_score', 'gender']
existing_numeric_cols = [col for col in numeric_cols if col in df.columns]

if existing_numeric_cols:
    plt.figure(figsize=(10, 6))
    corr = df[existing_numeric_cols + ['readmitted']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.show()
else:
    print("⚠️ No numeric columns found for correlation heatmap.")
