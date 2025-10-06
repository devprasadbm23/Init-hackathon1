import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Sample training data (replace with your actual data)
# Features: Age, BMI, Blood_Sugar, Pre_Existing_Conditions, Gravidity, Parity
X = np.array([
    [25, 22.5, 95, 0, 1, 0],
    [32, 28.4, 145, 1, 3, 2],
    [28, 24.1, 102, 0, 2, 1],
    [35, 31.2, 158, 1, 4, 3],
    [22, 20.8, 88, 0, 1, 0],
    [40, 35.5, 170, 1, 5, 4],
    [27, 23.6, 98, 0, 2, 1],
    [33, 29.8, 152, 1, 3, 2],
    [24, 21.5, 92, 0, 1, 0],
    [38, 33.2, 165, 1, 4, 3],
    [26, 22.9, 96, 0, 2, 1],
    [34, 30.5, 155, 1, 3, 2],
    [29, 25.3, 105, 0, 2, 1],
    [37, 32.8, 162, 1, 4, 3],
    [23, 21.2, 90, 0, 1, 0],
])

# Labels: 0 = Low Risk, 1 = High Risk
y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model
joblib.dump(model, 'model.pkl')
print("Model trained and saved successfully as 'model.pkl'")
print(f"Model type: {type(model)}")
print(f"Model has predict method: {hasattr(model, 'predict')}")

# Test the model
test_features = np.array([[32, 28.4, 145, 1, 3, 2]])
prediction = model.predict(test_features)
print(f"\nTest prediction: {'High Risk' if prediction[0] == 1 else 'Low Risk'}")