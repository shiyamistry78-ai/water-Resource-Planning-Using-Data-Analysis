import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score


# 1. Load Dataset
data = pd.read_csv("water_data.csv")

print("Dataset Preview")
print(data.head())


# 2. Select Features
X = data[['Year']]
y = data['Water_Usage']


# 3. Train Linear Regression Model
linear_model = LinearRegression()
linear_model.fit(X, y)


# 4. Prediction
linear_pred = linear_model.predict(X)


# 5. Model Evaluation
mse = mean_squared_error(y, linear_pred)
r2 = r2_score(y, linear_pred)

print("\nLinear Regression Results")
print("MSE:", mse)
print("R2 Score:", r2)


# 6. Polynomial Regression
poly = PolynomialFeatures(degree=2)

X_poly = poly.fit_transform(X)

poly_model = LinearRegression()
poly_model.fit(X_poly, y)

poly_pred = poly_model.predict(X_poly)


# 7. Future Prediction
future_years = pd.DataFrame({'Year':[2026,2027,2028,2029]})

future_linear = linear_model.predict(future_years)
future_poly = poly_model.predict(poly.transform(future_years))


print("\nFuture Prediction (Linear)")
print(future_linear)

print("\nFuture Prediction (Polynomial)")
print(future_poly)


# 8. Graph Visualization
plt.scatter(X, y, label="Actual Data")

plt.plot(X, linear_pred, color='red', label="Linear Regression")

plt.plot(X, poly_pred, color='green', label="Polynomial Regression")

plt.xlabel("Year")
plt.ylabel("Water Usage")
plt.title("Water Usage Prediction")

plt.legend()

plt.show()