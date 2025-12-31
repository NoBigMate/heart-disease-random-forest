import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.impute import SimpleImputer

# 1. Load the dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
df = pd.read_csv(url, names=names, na_values="?")

# 2. Preprocessing
# Fill missing values with the median
imputer = SimpleImputer(strategy='median')
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

# Convert target to binary: 0 (no disease) and 1 (disease present)
# Original UCI data uses 0 for healthy and 1,2,3,4 for varying stages of heart disease
df_imputed['target'] = df_imputed['target'].apply(lambda x: 1 if x > 0 else 0)

# Define features and target
X = df_imputed.drop('target', axis=1)
y = df_imputed['target']

# Split into 80% train and 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train baseline model
rf_baseline = RandomForestClassifier(random_state=42)
rf_baseline.fit(X_train, y_train)

# Evaluate baseline
y_pred_base = rf_baseline.predict(X_test)
baseline_acc = accuracy_score(y_test, y_pred_base)
print(f"Baseline Accuracy: {baseline_acc:.4f}")

# Define the parameter grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}

# Initialize GridSearchCV
grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=42), 
                           param_grid=param_grid, 
                           cv=5, n_jobs=-1, verbose=1)

# Fit the grid search
grid_search.fit(X_train, y_train)

# Best parameters found
print(f"Best Parameters: {grid_search.best_params_}")

# Evaluate the tuned model
rf_tuned = grid_search.best_estimator_
y_pred_tuned = rf_tuned.predict(X_test)
tuned_acc = accuracy_score(y_test, y_pred_tuned)
print(f"Tuned Accuracy: {tuned_acc:.4f}")

print("\n--- Baseline vs Tuned Comparison ---")
print(f"Accuracy Improvement: {tuned_acc - baseline_acc:.4f}")

# Classification Report for Tuned Model
print("\nClassification Report (Tuned Model):")
print(classification_report(y_test, y_pred_tuned))

# Confusion Matrix Visualization
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred_tuned), annot=True, fmt='d', cmap='Reds')
plt.title('Confusion Matrix: Tuned Random Forest')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()
