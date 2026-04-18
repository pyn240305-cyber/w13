import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

np.random.seed(42)

normal = np.random.normal(loc=50, scale=10, size=(200, 2))

fraud = np.random.normal(loc=120, scale=5, size=(20, 2))

X = np.vstack((normal, fraud))

# 0 = normal, 1 = anomaly
y = np.array([0]*200 + [1]*20)

model = IsolationForest(contamination=0.1, random_state=42)
model.fit(X)

pred = model.predict(X)

# sklearn: 1 = normal, -1 = anomaly
y_pred = np.where(pred == 1, 0, 1)

print("Accuracy:", accuracy_score(y, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y, y_pred))
print("\nClassification Report:")
print(classification_report(y, y_pred))

plt.figure(figsize=(8,6))
plt.scatter(X[y_pred==0][:,0], X[y_pred==0][:,1], label="Normal")
plt.scatter(X[y_pred==1][:,0], X[y_pred==1][:,1], label="Anomaly")
plt.title("Transaction Anomaly Detection")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()