"""
Visualization Functions
Reusable plotting functions for the healthcare readmission prediction project.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import joblib

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


def plot_feature_importance(model, feature_names, top_n=10, save_path=None):
    """
    Plot feature importance from a trained Random Forest model.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model with feature_importances_ attribute
    feature_names : list
        List of feature names
    top_n : int
        Number of top features to display
    save_path : str, optional
        Path to save the figure
    
    Returns:
    --------
    matplotlib.figure.Figure
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("viridis", top_n)
    
    ax.barh(range(top_n), importances[indices], color=colors)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.invert_yaxis()
    ax.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(importances[indices]):
        ax.text(v + 0.001, i, f'{v:.4f}', va='center', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_class_distribution(original_dist, balanced_dist, save_path=None):
    """
    Plot class distribution before and after augmentation.
    
    Parameters:
    -----------
    original_dist : dict
        Original class distribution {0: count, 1: count}
    balanced_dist : dict
        Balanced class distribution {0: count, 1: count}
    save_path : str, optional
        Path to save the figure
    
    Returns:
    --------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Original distribution
    classes = list(original_dist.keys())
    counts_orig = list(original_dist.values())
    colors = ['#FF6B6B', '#4ECDC4']
    
    axes[0].bar(classes, counts_orig, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[0].set_xlabel('Readmission Status', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Count', fontsize=12, fontweight='bold')
    axes[0].set_title('Original Class Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xticks(classes)
    axes[0].set_xticklabels(['Not Readmitted (0)', 'Readmitted (1)'])
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(counts_orig):
        axes[0].text(classes[i], v + max(counts_orig) * 0.02, str(v), 
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Balanced distribution
    counts_bal = list(balanced_dist.values())
    axes[1].bar(classes, counts_bal, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[1].set_xlabel('Readmission Status', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Count', fontsize=12, fontweight='bold')
    axes[1].set_title('Balanced Class Distribution (After Augmentation)', fontsize=14, fontweight='bold')
    axes[1].set_xticks(classes)
    axes[1].set_xticklabels(['Not Readmitted (0)', 'Readmitted (1)'])
    axes[1].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(counts_bal):
        axes[1].text(classes[i], v + max(counts_bal) * 0.02, str(v), 
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """
    Plot confusion matrix.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    save_path : str, optional
        Path to save the figure
    
    Returns:
    --------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, 
                                   display_labels=['Not Readmitted', 'Readmitted'])
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_prediction_confidence(probabilities, prediction, save_path=None):
    """
    Plot prediction confidence as a gauge/bar chart.
    
    Parameters:
    -----------
    probabilities : array-like
        Prediction probabilities [prob_class_0, prob_class_1]
    prediction : int
        Predicted class (0 or 1)
    save_path : str, optional
        Path to save the figure
    
    Returns:
    --------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    
    classes = ['Not Readmitted (0)', 'Readmitted (1)']
    colors = ['#4ECDC4', '#FF6B6B']
    
    bars = ax.barh(classes, probabilities, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    
    # Highlight the predicted class
    bars[prediction].set_alpha(1.0)
    bars[prediction].set_edgecolor('gold')
    bars[prediction].set_linewidth(3)
    
    ax.set_xlabel('Probability', fontsize=12, fontweight='bold')
    ax.set_title('Prediction Confidence', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(probabilities):
        ax.text(v + 0.02, i, f'{v:.2%}', va='center', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def create_patient_summary_table(patient_data):
    """
    Create a formatted table of patient data.
    
    Parameters:
    -----------
    patient_data : dict
        Dictionary containing patient information
    
    Returns:
    --------
    pandas.DataFrame
    """
    df = pd.DataFrame({
        'Feature': list(patient_data.keys()),
        'Value': list(patient_data.values())
    })
    return df


def get_feature_names_from_preprocessor(preprocessor, numeric_cols, categorical_cols):
    """
    Extract feature names after one-hot encoding.
    
    Parameters:
    -----------
    preprocessor : ColumnTransformer
        Fitted preprocessor
    numeric_cols : list
        List of numeric column names
    categorical_cols : list
        List of categorical column names
    
    Returns:
    --------
    list : Feature names after preprocessing
    """
    # Get the OneHotEncoder from the preprocessor
    ohe = preprocessor.named_transformers_['onehot']
    
    # Get categorical feature names after one-hot encoding
    cat_features = []
    for i, col in enumerate(categorical_cols):
        categories = ohe.categories_[i][1:]  # Skip first due to drop='first'
        cat_features.extend([f"{col}_{cat}" for cat in categories])
    
    # Combine with numeric features
    all_features = cat_features + numeric_cols
    
    return all_features


if __name__ == "__main__":
    # Demo: Load model and create visualizations
    print("📊 Creating demo visualizations...")
    
    try:
        model = joblib.load("model.pkl")
        preprocessor = joblib.load("preprocessor.pkl")
        metadata = joblib.load("model_metadata.pkl")
        
        # Get feature names
        feature_names = get_feature_names_from_preprocessor(
            preprocessor, 
            metadata['numeric_cols'], 
            metadata['categorical_cols']
        )
        
        # Plot feature importance
        plot_feature_importance(model, feature_names, top_n=15, save_path="feature_importance.png")
        print("✅ Feature importance plot saved as 'feature_importance.png'")
        
        # Plot class distribution
        plot_class_distribution(
            metadata['original_class_dist'], 
            metadata['balanced_class_dist'],
            save_path="class_distribution.png"
        )
        print("✅ Class distribution plot saved as 'class_distribution.png'")
        
    except FileNotFoundError:
        print("❌ Model files not found. Please run 'train_and_save_model.py' first.")

