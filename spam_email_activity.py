# ==========================================
# SPAM EMAIL DETECTION USING ML
# ==========================================

import pandas as pd
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==========================================
# STEP 1: Load Dataset
# ==========================================

data = pd.read_csv("spam.csv", encoding="latin-1")

data = data[['v1','v2']]
data.columns = ['label','message']

print("First 5 rows:")
print(data.head())

# ==========================================
# STEP 2: Preprocessing
# ==========================================

def clean_text(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    return text

data['message'] = data['message'].apply(clean_text)

# Convert labels to numbers
data['label'] = data['label'].map({'ham':0, 'spam':1})

# ==========================================
# STEP 3: Split Data
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    data['message'], data['label'],
    test_size=0.2,
    random_state=42
)

# ==========================================
# STEP 4: Convert Text to Numbers
# ==========================================

vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ==========================================
# STEP 5: Train Model
# ==========================================

model = LogisticRegression()
model.fit(X_train_vec, y_train)

# ==========================================
# STEP 6: Evaluate Model
# ==========================================

predictions = model.predict(X_test_vec)

print("\nAccuracy:", accuracy_score(y_test, predictions))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, predictions))
print("\nClassification Report:\n", classification_report(y_test, predictions))