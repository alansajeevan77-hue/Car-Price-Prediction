import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("carprices.txt")

print(data.head())

# -----------------------------
# Remove unwanted columns
# -----------------------------
data = data.drop(columns=["url", "price"])

# -----------------------------
# Convert Mileage to Numeric
# -----------------------------
def extract_mileage(value):
    if pd.isna(value):
        return np.nan

    value = str(value)

    match = re.search(r"\d+\.?\d*", value)

    if match:
        return float(match.group())

    return np.nan

data["Milage"] = data["Milage"].apply(extract_mileage)

# Fill missing mileage with average
data["Milage"].fillna(data["Milage"].mean(), inplace=True)

# -----------------------------
# Fill Missing Values
# -----------------------------
data["fuel"] = data["fuel"].fillna("Unknown")
data["Type"] = data["Type"].fillna("Unknown")

# -----------------------------
# Graph 1 : Price Distribution
# -----------------------------
plt.figure(figsize=(8,5))
sns.histplot(data["max_price"], bins=20, kde=True)
plt.title("Price Distribution")
plt.show()

# -----------------------------
# Graph 2 : Fuel Type Count
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x="fuel", data=data)
plt.title("Fuel Types")
plt.xticks(rotation=20)
plt.show()

# -----------------------------
# Graph 3 : Mileage vs Price
# -----------------------------
plt.figure(figsize=(8,5))
sns.scatterplot(x="Milage", y="max_price", data=data)
plt.title("Mileage vs Price")
plt.show()

# -----------------------------
# Encode Categorical Columns
# -----------------------------
le_model = LabelEncoder()
le_fuel = LabelEncoder()
le_type = LabelEncoder()

data["model"] = le_model.fit_transform(data["model"])
data["fuel"] = le_fuel.fit_transform(data["fuel"])
data["Type"] = le_type.fit_transform(data["Type"])

# -----------------------------
# Correlation Heatmap
# -----------------------------
plt.figure(figsize=(8,6))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# -----------------------------
# Features and Target
# -----------------------------
X = data.drop("max_price", axis=1)
y = data["max_price"]

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = LinearRegression()

model.fit(X_train, y_train)

# -----------------------------
# Predict
# -----------------------------
pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
mae = mean_absolute_error(y_test, pred)
mse = mean_squared_error(y_test, pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, pred)

print("\nPerformance")
print("----------------")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2  :", r2)

# -----------------------------
# Graph 5 : Actual vs Predicted
# -----------------------------
plt.figure(figsize=(6,6))

plt.scatter(y_test, pred)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.show()

# -----------------------------
# Graph 6 : Prediction Error
# -----------------------------
errors = y_test - pred

plt.figure(figsize=(7,5))

plt.scatter(pred, errors)

plt.axhline(0, color="red")

plt.xlabel("Predicted Price")
plt.ylabel("Error")

plt.title("Prediction Error")
plt.show()

# -----------------------------
# Graph 7 : Residual Distribution
# -----------------------------
plt.figure(figsize=(7,5))

sns.histplot(errors, kde=True)

plt.title("Residual Distribution")
plt.show()

# -----------------------------
# Graph 8 : Feature Importance
# -----------------------------
importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

importance = importance.sort_values(by="Coefficient")

plt.figure(figsize=(7,4))

plt.barh(
    importance["Feature"],
    importance["Coefficient"]
)

plt.title("Feature Importance")

plt.show()

# -----------------------------
# Graph 9 : Performance Metrics
# -----------------------------
metrics = ["MAE", "RMSE", "R2"]
values = [mae, rmse, r2]

plt.figure(figsize=(6,4))

plt.bar(metrics, values)

plt.title("Model Performance")

plt.show()

# -----------------------------
# Predict New Car
# -----------------------------
print("\nAvailable Models:")
print(le_model.classes_)

model_name = input("\nEnter Model: ")
mileage = float(input("Mileage: "))

print("\nAvailable Fuel Types:")
print(le_fuel.classes_)

fuel = input("Fuel: ")

print("\nAvailable Transmission Types:")
print(le_type.classes_)

trans = input("Transmission: ")

new_car = [[
    le_model.transform([model_name])[0],
    mileage,
    le_fuel.transform([fuel])[0],
    le_type.transform([trans])[0]
]]

predicted = model.predict(new_car)

print("\nPredicted Price = ₹{:,.0f}".format(predicted[0]))