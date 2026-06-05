import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

print("⏳ Generating Car Dataset locally...")


data = {
    'Horsepower': [100, 150, 120, 200, 250, 90, 110, 180, 220, 130, 160, 300, 140, 95, 210],
    'Mileage': [50000, 30000, 45000, 15000, 10000, 70000, 60000, 25000, 20000, 40000, 35000, 5000, 42000, 65000, 18000],
    'EngineSize': [1.5, 2.0, 1.6, 2.5, 3.0, 1.2, 1.4, 2.2, 2.5, 1.8, 2.0, 3.5, 1.6, 1.3, 2.4],
    'Age_Years': [5, 3, 4, 2, 1, 7, 6, 3, 2, 4, 3, 1, 4, 6, 2],
    'Price': [12000, 18500, 14000, 25000, 32000, 85000/10, 10500, 22000, 27500, 15500, 19000, 45000, 14800, 9000, 26000]
}


data['Price'][5] = 8500

df = pd.DataFrame(data)

print("\n📊 First 5 rows of Car Dataset:")
print(df.head())

X = df[['Horsepower', 'Mileage', 'EngineSize', 'Age_Years']]
y = df['Price']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


print("\n🤖 Training Car Price Prediction Model...")
model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
print(f"✅ Model Trained! Accuracy (R2 Score): {r2_score(y_test, y_pred) * 100:.2f}%")


plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, color='purple', edgecolors='k', s=100, label='Predictions')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', label='Perfect Fit')
plt.title('Car Price Prediction: Actual vs Predicted')
plt.xlabel('Actual Price ($)')
plt.ylabel('Predicted Price ($)')
plt.legend()
plt.grid(True)
plt.show()