# ==========================================
# STEP A: Define the Real-World Problem
# ==========================================
# Problem: We need to automatically classify iris flowers based on their size.
# Input: Sepal Length, Sepal Width, Petal Length, Petal Width
# Output: Species (Setosa, Versicolor, Virginica)

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ==========================================
# STEP B: Dataset Exploration
# ==========================================
print("--- Loading Dataset ---")
# We use the 'load_iris' function from sklearn which has the data built-in
data = load_iris()

# Convert it to a readable table (DataFrame) just to look at it
df = pd.DataFrame(data.data, columns=data.feature_names)
df['species'] = data.target

# Display the first 5 rows to understand what the data looks like
print(df.head())
print("\n") # Just a new line for spacing

# ==========================================
# STEP C: Pre-processing (Splitting)
# ==========================================
print("--- Splitting Data ---")
# X = The input features (The measurements)
# y = The target label (The flower name)
X = data.data
y = data.target

# Split data: 80% for Training (learning), 20% for Testing (checking)
# random_state=42 ensures we get the same split every time
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training Data Size: {len(X_train)}")
print(f"Testing Data Size: {len(X_test)}")
print("\n")

# ==========================================
# STEP D: Model Design & Implementation
# ==========================================
print("--- Training Model ---")
# We use a Decision Tree (it asks yes/no questions to classify)
model = DecisionTreeClassifier()

# The model 'learns' from the training data
model.fit(X_train, y_train)
print("Model training complete.")
print("\n")

# ==========================================
# STEP E: Calculate Accuracy & Results
# ==========================================
print("--- Evaluation ---")
# Ask the model to predict the species for the test data
predictions = model.predict(X_test)

# Calculate how many it got right
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Show the Confusion Matrix (A table of correct vs incorrect guesses)
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))