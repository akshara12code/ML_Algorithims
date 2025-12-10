import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Read the CSV file
df = pd.read_csv(r'C:\Users\Akshara Srivastava\Downloads\priceprediction.csv')

# Display basic information about the dataset
print("Dataset Information:")
print(df.head())
print(f"\nDataset shape: {df.shape}")
print(f"Missing values: {df.isnull().sum()}")

# Prepare the data
X = df[['area']].values  # Features (independent variable)
y = df['price'].values   # Target (dependent variable)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)  # Training the model using fit function

# Make predictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Display model parameters
print(f"\nModel Parameters:")
print(f"Coefficient (slope): {model.coef_[0]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")
print(f"Equation: Price = {model.coef_[0]:.4f} * Area + {model.intercept_:.4f}")

# Evaluate the model
train_mse = mean_squared_error(y_train, y_pred_train)
test_mse = mean_squared_error(y_test, y_pred_test)
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)

print(f"\nModel Performance:")
print(f"Training MSE: {train_mse:.2f}")
print(f"Testing MSE: {test_mse:.2f}")
print(f"Training R²: {train_r2:.4f}")
print(f"Testing R²: {test_r2:.4f}")

# Visualize the results
plt.figure(figsize=(12, 5))

# Plot 1: Training data with regression line
plt.subplot(1, 2, 1)
plt.scatter(X_train, y_train, color='blue', alpha=0.6, label='Training Data')
plt.plot(X_train, y_pred_train, color='red', linewidth=2, label='Regression Line')
plt.xlabel('Area')
plt.ylabel('Price')
plt.title('Linear Regression - Training Data')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: All data with regression line
plt.subplot(1, 2, 2)
plt.scatter(X, y, color='green', alpha=0.6, label='All Data')
X_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
y_line = model.predict(X_line)
plt.plot(X_line, y_line, color='red', linewidth=2, label='Regression Line')
plt.xlabel('Area')
plt.ylabel('Price')
plt.title('Linear Regression - All Data')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Make predictions for new data
print(f"\nPredictions for new areas:")
new_areas = np.array([[2000], [3000], [5000], [6000]])
predictions = model.predict(new_areas)
for area, pred in zip(new_areas.flatten(), predictions):
    print(f"Area: {area} sq ft -> Predicted Price: ${pred:.2f}")

# Display actual vs predicted for test set
print(f"\nActual vs Predicted (Test Set):")
for actual, predicted in zip(y_test, y_pred_test):
    print(f"Actual: ${actual:.2f}, Predicted: ${predicted:.2f}, Difference: ${abs(actual-predicted):.2f}")