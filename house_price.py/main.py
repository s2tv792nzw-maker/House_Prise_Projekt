from sklearn.datasets import fetch_california_housing
import pandas as pd

housing = fetch_california_housing()

df = pd.DataFrame(housing.data, columns=housing.feature_names)
df["Price"] = housing.target

print(df.head())
print(df.info())

import matplotlib.pyplot as plt

df["Price"].hist(bins=30)

plt.title("House Price Distribution")
plt.xlabel("Price")
plt.ylabel("Count")
#plt.show()

correlation = df.corr()
print(correlation["Price"].sort_values(ascending=False))

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X = df.drop("Price", axis=1)
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

score = model.score(X_test, y_test)

print("Model Accuracy:", score)

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("Random Forest R2:", r2_score(y_test, rf_pred))
print("Random Forest MAE:", mean_absolute_error(y_test, rf_pred))

importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance)

plt.figure(figsize=(8, 5))

plt.bar(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.title("Feature Importance in House Price Prediction")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.xticks(rotation=45)
plt.tight_layout()

#plt.show()

new_house = [[
    8.0,   # MedInc
    20.0,  # HouseAge
    6.0,   # AveRooms
    1.0,   # AveBedrms
    1000,  # Population
    3.0,   # AveOccup
    34.0,  # Latitude
    -118.0 # Longitude
]]

predicted_price = rf_model.predict(new_house)

print("Predicted House Price:", predicted_price)