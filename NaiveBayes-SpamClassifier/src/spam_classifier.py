import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Sample dataset
data = {
    "text": [
        "Win money now",
        "Hello how are you",
        "Claim your free prize",
        "Let's meet tomorrow",
        "You won a lottery",
        "Are you coming today",
        "Free offer just for you",
        "Call me when you're free"
    ],
    "label": [
        "spam",
        "ham",
        "spam",
        "ham",
        "spam",
        "ham",
        "spam",
        "ham"
    ]
}

# Create DataFrame
df = pd.DataFrame(data)

# Convert text to numerical features (Bag of Words)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Test custom message
sample_text = ["I am free today"]
sample_vector = vectorizer.transform(sample_text)
prediction = model.predict(sample_vector)

print("\nMessage:", sample_text[0])
print("Prediction:", prediction[0])