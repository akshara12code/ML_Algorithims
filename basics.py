import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Custom dataset with 10 data items (Age, Salary)
age = [22, 25, 28, 30, 35, 40, 45, 50, 55, 60]
salary = [35000, 42000, 48000, 55000, 65000, 75000, 85000, 95000, 105000, 115000]

print("Custom Dataset:")
print("Age  | Salary")
print("-" * 15)
for i in range(len(age)):
    print(f"{age[i]:<4} | ${salary[i]}")

# Calculate averages
print(f"\nAverage age: {sum(age)/len(age):.1f}")
print(f"Average salary: ${sum(salary)/len(salary):.2f}")

# Convert to numpy arrays and reshape for sklearn
X = np.array(age).reshape(-1, 1)  # Independent variable (age)
y = np.array(salary)              # Dependent variable (salary)

# Create and train the linear regression model
model = LinearRegression()
model.fit(X, y)  # Training the model using fit function

# Make predictions for all data points
y_pred = model.predict(X)

# Display model parameters
print(f"\nModel Parameters:")
print(f"Coefficient (slope): {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")
print(f"Equation: Salary = {model.coef_[0]:.2f} * Age + {model.intercept_:.2f}")

# Evaluate the model
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

print(f"\nModel Performance:")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.4f}")

# PREDICT SALARY FOR AGE 27
target_age = 27
predicted_salary = model.predict([[target_age]])[0]

print(f"\n{'='*50}")
print(f"PREDICTION FOR AGE {target_age}:")
print(f"Predicted Salary: ${predicted_salary:.2f}")
print(f"{'='*50}")

# Visualize the results
plt.figure(figsize=(12, 8))

# Create extended line for better visualization
age_range = np.linspace(20, 65, 100).reshape(-1, 1)
salary_line = model.predict(age_range)

plt.scatter(age, salary, color='blue', alpha=0.7, s=80, label='Training Data', zorder=5)
plt.plot(age_range, salary_line, color='red', linewidth=2, label='Regression Line')

# Highlight the prediction for age 27
plt.scatter([target_age], [predicted_salary], color='green', s=150, marker='*', 
           label=f'Prediction (Age {target_age})', zorder=6)
plt.annotate(f'Age {target_age}\nSalary: ${predicted_salary:.0f}', 
             xy=(target_age, predicted_salary), xytext=(target_age+5, predicted_salary+5000),
             arrowprops=dict(arrowstyle='->', color='green', lw=2),
             fontsize=12, ha='left', color='green', weight='bold')

plt.xlabel('Age', fontsize=12)
plt.ylabel('Salary ($)', fontsize=12)
plt.title('Linear Regression: Salary Prediction Based on Age', fontsize=14, weight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim(20, 65)
plt.ylim(30000, 120000)

# Format y-axis to show salary in thousands
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

plt.tight_layout()
plt.show()

# Display actual vs predicted values
print(f"\nActual vs Predicted Values:")
print(f"{'Age':<5} {'Actual Salary':<15} {'Predicted Salary':<17} {'Difference':<10}")
print("-" * 55)
for i in range(len(age)):
    diff = abs(salary[i] - y_pred[i])
    print(f"{age[i]:<5} ${salary[i]:<14.0f} ${y_pred[i]:<16.0f} ${diff:<9.0f}")

# Make predictions for different ages around 27
print(f"\nPredictions for nearby ages:")
nearby_ages = [25, 26, 27, 28, 29, 30]
for test_age in nearby_ages:
    pred_salary = model.predict([[test_age]])[0]
    print(f"Age {test_age}: ${pred_salary:.2f}")

# Additional insights
print(f"\nModel Insights:")
print(f"• For every 1 year increase in age, salary increases by ${model.coef_[0]:.2f}")
print(f"• The model explains {r2*100:.1f}% of the variance in salary")
print(f"• Age range in dataset: {min(age)} - {max(age)} years")
print(f"• Salary range in dataset: ${min(salary):,} - ${max(salary):,}")

# Correlation coefficient
correlation = np.corrcoef(age, salary)[0, 1]
print(f"• Correlation between age and salary: {correlation:.4f} (Strong positive correlation)")