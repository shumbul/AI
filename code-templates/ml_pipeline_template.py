"""
Complete Machine Learning Pipeline Template
Use this as starting point for any ML project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. CONFIGURATION
# ============================================
class Config:
    # TODO: Customize these settings
    DATA_PATH = 'data/dataset.csv'
    MODEL_PATH = 'models/model.pkl'
    SCALER_PATH = 'models/scaler.pkl'
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    TARGET_COLUMN = 'target'  # Change to your target column name

# ============================================
# 2. DATA LOADING
# ============================================
def load_data(path):
    """Load dataset from CSV"""
    print(f"Loading data from {path}...")
    df = pd.read_csv(path)
    print(f"Data shape: {df.shape}")
    return df

# ============================================
# 3. EXPLORATORY DATA ANALYSIS
# ============================================
def perform_eda(df):
    """Explore the dataset"""
    print("\n" + "="*50)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*50)
    
    # Basic info
    print("\nDataset Info:")
    print(df.info())
    
    # Statistical summary
    print("\nStatistical Summary:")
    print(df.describe())
    
    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    # Target distribution
    print(f"\nTarget Distribution:")
    print(df[Config.TARGET_COLUMN].value_counts())
    
    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Distribution of numerical features
    df.hist(ax=axes[0, 0], bins=20)
    axes[0, 0].set_title('Feature Distributions')
    
    # Correlation heatmap
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, ax=axes[0, 1], cmap='coolwarm')
    axes[0, 1].set_title('Correlation Matrix')
    
    # Target distribution
    df[Config.TARGET_COLUMN].value_counts().plot(kind='bar', ax=axes[1, 0])
    axes[1, 0].set_title('Target Distribution')
    
    plt.tight_layout()
    plt.savefig('eda_results.png')
    print("\nEDA visualizations saved to 'eda_results.png'")

# ============================================
# 4. DATA PREPROCESSING
# ============================================
def preprocess_data(df):
    """Clean and prepare data for modeling"""
    print("\n" + "="*50)
    print("DATA PREPROCESSING")
    print("="*50)
    
    # TODO: Customize preprocessing steps
    
    # Handle missing values
    print("\nHandling missing values...")
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype == 'object':
                df[col].fillna(df[col].mode()[0], inplace=True)
            else:
                df[col].fillna(df[col].mean(), inplace=True)
    
    # Encode categorical variables
    print("Encoding categorical variables...")
    categorical_cols = df.select_dtypes(include=['object']).columns
    categorical_cols = [col for col in categorical_cols if col != Config.TARGET_COLUMN]
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
    
    # Feature engineering (TODO: Add your custom features)
    print("Feature engineering...")
    # Example: df['new_feature'] = df['feature1'] * df['feature2']
    
    print("Preprocessing completed!")
    return df

# ============================================
# 5. FEATURE SELECTION
# ============================================
def select_features(X, y):
    """Select most important features"""
    from sklearn.feature_selection import SelectKBest, f_classif
    
    print("\n" + "="*50)
    print("FEATURE SELECTION")
    print("="*50)
    
    # TODO: Customize number of features
    k = min(10, X.shape[1])  # Select top 10 features or all if less
    
    selector = SelectKBest(score_func=f_classif, k=k)
    X_selected = selector.fit_transform(X, y)
    
    # Get selected feature names
    selected_features = X.columns[selector.get_support()].tolist()
    print(f"\nSelected {k} features: {selected_features}")
    
    return X_selected, selected_features

# ============================================
# 6. MODEL TRAINING
# ============================================
def train_model(X_train, y_train):
    """Train multiple models and select the best"""
    print("\n" + "="*50)
    print("MODEL TRAINING")
    print("="*50)
    
    # TODO: Add/remove models as needed
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=Config.RANDOM_STATE),
        'Decision Tree': DecisionTreeClassifier(random_state=Config.RANDOM_STATE),
        'Random Forest': RandomForestClassifier(random_state=Config.RANDOM_STATE),
        'Gradient Boosting': GradientBoostingClassifier(random_state=Config.RANDOM_STATE),
        'SVM': SVC(random_state=Config.RANDOM_STATE)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        
        # Train on full training set
        model.fit(X_train, y_train)
        
        results[name] = {
            'model': model,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        print(f"{name} - CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    # Select best model
    best_model_name = max(results, key=lambda x: results[x]['cv_mean'])
    best_model = results[best_model_name]['model']
    
    print(f"\nBest Model: {best_model_name}")
    
    return best_model, results

# ============================================
# 7. HYPERPARAMETER TUNING
# ============================================
def tune_hyperparameters(model, X_train, y_train):
    """Optimize model hyperparameters"""
    print("\n" + "="*50)
    print("HYPERPARAMETER TUNING")
    print("="*50)
    
    # TODO: Customize parameter grid for your model
    from sklearn.ensemble import RandomForestClassifier
    
    if isinstance(model, RandomForestClassifier):
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
    else:
        # Add param grids for other models
        param_grid = {}
    
    if param_grid:
        grid_search = GridSearchCV(
            model, 
            param_grid, 
            cv=5, 
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"\nBest Parameters: {grid_search.best_params_}")
        print(f"Best CV Score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    return model

# ============================================
# 8. MODEL EVALUATION
# ============================================
def evaluate_model(model, X_test, y_test):
    """Comprehensive model evaluation"""
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {accuracy:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    print("\nConfusion matrix saved to 'confusion_matrix.png'")
    
    return accuracy

# ============================================
# 9. SAVE MODEL
# ============================================
def save_model(model, scaler, path=Config.MODEL_PATH):
    """Save trained model and scaler"""
    print("\n" + "="*50)
    print("SAVING MODEL")
    print("="*50)
    
    joblib.dump(model, path)
    joblib.dump(scaler, Config.SCALER_PATH)
    
    print(f"Model saved to {path}")
    print(f"Scaler saved to {Config.SCALER_PATH}")

# ============================================
# 10. LOAD MODEL
# ============================================
def load_model(path=Config.MODEL_PATH):
    """Load saved model"""
    model = joblib.load(path)
    scaler = joblib.load(Config.SCALER_PATH)
    return model, scaler

# ============================================
# 11. PREDICTION FUNCTION
# ============================================
def predict_new_data(model, scaler, new_data):
    """Make predictions on new data"""
    # Preprocess
    new_data_scaled = scaler.transform(new_data)
    
    # Predict
    prediction = model.predict(new_data_scaled)
    probability = model.predict_proba(new_data_scaled)
    
    return prediction, probability

# ============================================
# MAIN PIPELINE
# ============================================
def main():
    """Execute the complete ML pipeline"""
    print("="*50)
    print("MACHINE LEARNING PIPELINE")
    print("="*50)
    
    # 1. Load data
    df = load_data(Config.DATA_PATH)
    
    # 2. EDA
    perform_eda(df)
    
    # 3. Preprocess
    df = preprocess_data(df)
    
    # 4. Split features and target
    X = df.drop(Config.TARGET_COLUMN, axis=1)
    y = df[Config.TARGET_COLUMN]
    
    # 5. Feature selection (optional)
    # X, selected_features = select_features(X, y)
    
    # 6. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE, stratify=y
    )
    
    # 7. Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 8. Train models
    best_model, results = train_model(X_train, y_train)
    
    # 9. Hyperparameter tuning
    tuned_model = tune_hyperparameters(best_model, X_train, y_train)
    
    # 10. Evaluate
    accuracy = evaluate_model(tuned_model, X_test, y_test)
    
    # 11. Save model
    save_model(tuned_model, scaler)
    
    print("\n" + "="*50)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*50)
    print(f"Final Test Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    main()
