# Step 1: Import essential packages
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Step 2: Reading the dataset
df = pd.read_csv("HR_comma_sep.csv")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# Step 3: Data preprocessing and exploration
print("\nDataset info:")
print(df.info())
print("\nMissing values:")
print(df.isnull().sum())
print("\nDataset description:")
print(df.describe())

# Check unique values in categorical columns
print("\nUnique values in categorical columns:")
for col in df.select_dtypes(include=['object']).columns:
    print(f"{col}: {df[col].unique()}")

# Plotting 1: Data Exploration Plots
plt.figure(figsize=(15, 10))

# Target variable distribution
plt.subplot(2, 3, 1)
if 'left' in df.columns:
    df['left'].value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
    plt.title('Distribution of Target Variable (Left)')
    plt.xlabel('Left (0=Stayed, 1=Left)')
    plt.ylabel('Count')
    plt.xticks(rotation=0)

# Correlation heatmap
plt.subplot(2, 3, 2)
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Correlation Heatmap')

# Distribution of satisfaction level
plt.subplot(2, 3, 3)
if 'satisfaction_level' in df.columns:
    plt.hist(df['satisfaction_level'], bins=30, alpha=0.7, color='green')
    plt.title('Distribution of Satisfaction Level')
    plt.xlabel('Satisfaction Level')
    plt.ylabel('Frequency')

# Distribution of last evaluation
plt.subplot(2, 3, 4)
if 'last_evaluation' in df.columns:
    plt.hist(df['last_evaluation'], bins=30, alpha=0.7, color='orange')
    plt.title('Distribution of Last Evaluation')
    plt.xlabel('Last Evaluation')
    plt.ylabel('Frequency')

# Average monthly hours
plt.subplot(2, 3, 5)
if 'average_montly_hours' in df.columns:
    plt.hist(df['average_montly_hours'], bins=30, alpha=0.7, color='purple')
    plt.title('Distribution of Monthly Hours')
    plt.xlabel('Average Monthly Hours')
    plt.ylabel('Frequency')
elif 'average_monthly_hours' in df.columns:
    plt.hist(df['average_monthly_hours'], bins=30, alpha=0.7, color='purple')
    plt.title('Distribution of Monthly Hours')
    plt.xlabel('Average Monthly Hours')
    plt.ylabel('Frequency')

# Salary distribution
plt.subplot(2, 3, 6)
if 'salary' in df.columns:
    df['salary'].value_counts().plot(kind='bar', color=['lightcoral', 'lightblue', 'lightgreen'])
    plt.title('Salary Distribution')
    plt.xlabel('Salary Level')
    plt.ylabel('Count')
    plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Step 4: Removing unnecessary columns (if any)
# Let's assume we want to keep all columns for this example
# If you need to remove specific columns, use:
# df = df.drop(['column_name'], axis=1)

print("\nColumns in dataset:", df.columns.tolist())

# Handle categorical variables (convert to numerical)
# Assuming 'left' is our target variable and other categorical variables need encoding
if 'salary' in df.columns:
    df['salary'] = df['salary'].map({'low': 0, 'medium': 1, 'high': 2})

if 'Department' in df.columns or 'sales' in df.columns:
    # Get dummies for department column
    dept_col = 'Department' if 'Department' in df.columns else 'sales'
    df = pd.get_dummies(df, columns=[dept_col], drop_first=True)

# Step 5: Prepare features and target variable
# Assuming 'left' is the target variable (0 = stayed, 1 = left)
if 'left' in df.columns:
    X = df.drop('left', axis=1)
    y = df['left']
else:
    # If column names are different, adjust accordingly
    print("Available columns:", df.columns.tolist())
    print("Please specify the target column name")

print("\nFeatures shape:", X.shape)
print("Target variable distribution:")
print(y.value_counts())

# Step 6: Splitting the dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Step 7: Feature scaling (optional but recommended for logistic regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 8: Instantiating the ML model
model = LogisticRegression(random_state=42, max_iter=1000)

# Step 9: Training the model
print("\nTraining the logistic regression model...")
model.fit(X_train_scaled, y_train)
print("Model training completed!")

# Step 10: Testing and prediction
print("\nMaking predictions...")
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)

# Step 11: Measuring the performance of the model with visualizations
print("\n" + "="*50)
print("MODEL PERFORMANCE EVALUATION")
print("="*50)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Additional metrics
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba[:, 1])

print(f"\nAdditional Metrics:")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print(f"AUC-ROC: {auc:.4f}")

# Plotting 2: Model Performance Visualizations
plt.figure(figsize=(20, 12))

# Confusion Matrix Heatmap
plt.subplot(2, 4, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
           xticklabels=['Stayed', 'Left'], yticklabels=['Stayed', 'Left'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

# ROC Curve
plt.subplot(2, 4, 2)
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba[:, 1])
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")

# Precision-Recall Curve
plt.subplot(2, 4, 3)
from sklearn.metrics import precision_recall_curve, average_precision_score
precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_proba[:, 1])
avg_precision = average_precision_score(y_test, y_pred_proba[:, 1])
plt.plot(recall_vals, precision_vals, color='blue', lw=2, 
         label=f'Precision-Recall curve (AP = {avg_precision:.2f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend()

# Feature Importance Plot
plt.subplot(2, 4, 4)
feature_names = X.columns
coefficients = model.coef_[0]
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'coefficient': coefficients,
    'abs_coefficient': np.abs(coefficients)
}).sort_values('abs_coefficient', ascending=False)

# Plot top 10 features
top_features = feature_importance.head(10)
plt.barh(range(len(top_features)), top_features['abs_coefficient'], color='skyblue')
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('Absolute Coefficient Value')
plt.title('Top 10 Feature Importance')
plt.gca().invert_yaxis()

# Model Performance Metrics Bar Chart
plt.subplot(2, 4, 5)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
values = [accuracy, precision, recall, f1, auc]
colors = ['gold', 'lightcoral', 'lightblue', 'lightgreen', 'plum']
plt.bar(metrics, values, color=colors)
plt.title('Model Performance Metrics')
plt.ylabel('Score')
plt.ylim([0, 1])
for i, v in enumerate(values):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

# Prediction Probability Distribution
plt.subplot(2, 4, 6)
plt.hist(y_pred_proba[y_test == 0, 1], alpha=0.5, label='Stayed', bins=30, color='blue')
plt.hist(y_pred_proba[y_test == 1, 1], alpha=0.5, label='Left', bins=30, color='red')
plt.xlabel('Predicted Probability of Leaving')
plt.ylabel('Frequency')
plt.title('Prediction Probability Distribution')
plt.legend()

# Learning Curve (if you want to add it)
plt.subplot(2, 4, 7)
from sklearn.model_selection import learning_curve
train_sizes, train_scores, val_scores = learning_curve(
    model, X_train_scaled, y_train, cv=5, scoring='accuracy', 
    train_sizes=np.linspace(0.1, 1.0, 10), random_state=42)

train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)
val_std = np.std(val_scores, axis=1)

plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Accuracy')
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2, color='blue')
plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Accuracy')
plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.2, color='red')
plt.xlabel('Training Set Size')
plt.ylabel('Accuracy')
plt.title('Learning Curve')
plt.legend()

# Residuals Plot (for logistic regression, we'll show prediction errors)
plt.subplot(2, 4, 8)
residuals = y_test - y_pred_proba[:, 1]
plt.scatter(y_pred_proba[:, 1], residuals, alpha=0.6, color='purple')
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel('Predicted Probability')
plt.ylabel('Residuals (Actual - Predicted)')
plt.title('Residuals Plot')

plt.tight_layout()
plt.show()

# Feature importance table
print("\nFeature Importance (Coefficients):")
print(feature_importance.head(10))

# Sample predictions
print("\nSample Predictions (first 10):")
sample_df = pd.DataFrame({
    'Actual': y_test.iloc[:10].values,
    'Predicted': y_pred[:10],
    'Probability_Left': y_pred_proba[:10, 1]
})
print(sample_df)

print("\n" + "="*50)
print("ANALYSIS COMPLETED SUCCESSFULLY!")
print("="*50)