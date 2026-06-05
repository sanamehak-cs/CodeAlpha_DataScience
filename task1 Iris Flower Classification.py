import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


print("⏳ Loading Iris Dataset...")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
column_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
df = pd.read_csv(url, names=column_names)
print("✅ Dataset loaded successfully!\n")


print("📊 First 5 rows of the dataset:")
print(df.head(), "\n")

print("📋 Dataset Summary:")
print(df.info(), "\n")


X = df.drop('species', axis=1)  # Features: Sepal/Petal lengths & widths
y = df['species']               # Target: Flower Name

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 5. Feature Scaling (Data Normalization)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


print("🤖 Training K-Nearest Neighbors (KNN) Classifier...")
knn = KNeighborsClassifier(n_neighbors=3) # K=3
knn.fit(X_train, y_train)
print("✅ Model trained!\n")


y_pred = knn.predict(X_test)


print("🎯 --- Model Evaluation ---")
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy Score: {accuracy * 100:.2f}%\n")

print("📝 Classification Report:")
print(classification_report(y_test, y_pred))


plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap='Blues', 
            xticklabels=knn.classes_, yticklabels=knn.classes_)
plt.title('Iris Flower Classification - Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()