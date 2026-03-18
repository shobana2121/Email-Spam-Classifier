import pandas as pd
import nltk
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords')

# Load dataset (Kaggle format fix)
data = pd.read_csv("dataset/spam.csv", encoding="latin-1")

# Keep only first two columns
data = data.iloc[:, 0:2]
data.columns = ['label', 'text']

# Map labels
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

print("Dataset size:", data.shape)
print(data.head())

X = data['text']
y = data['label']

# Vectorization
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,2))
X_vec = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred))

# Save
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nModel saved successfully!")
