"""CIE 2 - Activity 1: Multiple Linear Regression
Dataset: Scikit-learn Diabetes dataset
Dataset source: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html
Run in Google Colab or Jupyter Notebook.
"""

# 1. Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Load dataset
dataset = load_diabetes(as_frame=True)
df = dataset.frame
print("Dataset shape:", df.shape)
print("\nFirst five rows:\n", df.head())

# 3. Select features and target
features = ["bmi", "bp", "s5", "s6"]
X = df[features]
y = df["target"]

# 4. Inspect and preprocess data
print("\nMissing values in selected features:\n", X.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())
# The pipeline uses mean imputation. The selected dataset normally has no missing values.

# 5. Split data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print("\nTraining set:", X_train.shape)
print("Testing set:", X_test.shape)

# 6. Train the Multiple Linear Regression model
model = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("regression", LinearRegression())
])
model.fit(X_train, y_train)

# 7. Predict using the multiple-feature model
y_pred = model.predict(X_test)

# 8. Evaluate the multiple-feature model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
n = len(y_test)
p = len(features)
adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print("\n========== MULTIPLE LINEAR REGRESSION RESULTS ==========")
print(f"MAE: {mae:.3f}")
print(f"MSE: {mse:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"Test R-squared: {r2:.3f}")
print(f"Adjusted R-squared: {adjusted_r2:.3f}")

# 9. Compare with single-feature Linear Regression models
single_feature_results = []
for feature in features:
    single_model = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("regression", LinearRegression())
    ])
    single_model.fit(X_train[[feature]], y_train)
    single_pred = single_model.predict(X_test[[feature]])
    single_r2 = r2_score(y_test, single_pred)
    single_rmse = np.sqrt(mean_squared_error(y_test, single_pred))
    single_feature_results.append({
        "Feature": feature,
        "Test R-squared": single_r2,
        "RMSE": single_rmse
    })

comparison = pd.DataFrame(single_feature_results).sort_values(
    by="Test R-squared", ascending=False
)
print("\n========== SINGLE-FEATURE MODEL COMPARISON ==========")
print(comparison.to_string(index=False, formatters={
    "Test R-squared": "{:.3f}".format,
    "RMSE": "{:.3f}".format
}))

best_single_r2 = comparison.iloc[0]["Test R-squared"]
best_single_feature = comparison.iloc[0]["Feature"]
print(f"\nBest single feature: {best_single_feature}")
print(f"Best single-feature test R-squared: {best_single_r2:.3f}")
if r2 > best_single_r2:
    print("The multiple-feature model performed better than the best single-feature model.")
else:
    print("The multiple-feature model did not outperform the best single-feature model.")

# 10. Display regression equation coefficients
reg = model.named_steps["regression"]
print("\nIntercept:", round(reg.intercept_, 4))
print("Coefficients:")
for feature, coefficient in zip(features, reg.coef_):
    print(f"  {feature}: {coefficient:.4f}")

# 11. Actual vs. predicted values
results = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
print("\nFirst 10 actual vs predicted values:\n", results.head(10).round(2))

# 12. Visualization: Actual vs. predicted values
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, alpha=0.7, edgecolor="black")
minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())
plt.plot([minimum, maximum], [minimum, maximum], "r--", label="Ideal prediction")
plt.xlabel("Actual target")
plt.ylabel("Predicted target")
plt.title("Activity 1 - Actual vs Predicted")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 13. Visualization: Residual plot
residuals = y_test.values - y_pred
plt.figure(figsize=(7, 5))
plt.scatter(y_pred, residuals, alpha=0.7, edgecolor="black")
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted target")
plt.ylabel("Residual (actual - predicted)")
plt.title("Activity 1 - Residual Plot")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 14. Visualization: Correlation heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df[features + ["target"]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Activity 1 - Correlation Heatmap")
plt.tight_layout()
plt.show()

# 15. Visualization: Regression coefficients
plt.figure(figsize=(7, 5))
plt.bar(features, reg.coef_)
plt.xlabel("Input feature")
plt.ylabel("Coefficient")
plt.title("Activity 1 - Regression Coefficients")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# 16. Conclusion
print("\n========== CONCLUSION ==========")
print("Multiple Linear Regression was trained using four input features:", ", ".join(features))
print(f"Test R-squared: {r2:.3f}; Adjusted R-squared: {adjusted_r2:.3f}; RMSE: {rmse:.3f}")
print(f"The best single-feature model used '{best_single_feature}' and had test R-squared {best_single_r2:.3f}.")
print("The comparison above shows whether using multiple features improved test performance.")
print("Educational dataset only; this is not a clinical prediction tool.")
