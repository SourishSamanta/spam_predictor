import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import nltk
from nltk.corpus import stopwords
import string
import joblib

# Download stopwords
nltk.download('stopwords')

# 1. Load dataset
df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "message"]

# 2. Convert ham/spam into 0/1
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

# 3. Clean the text
def clean_text(text):
    text = text.lower()  # lowercase
    text = "".join([char for char in text if char not in string.punctuation])  # remove punctuation
    words = text.split()
    stop_words = stopwords.words("english")
    words = [word for word in words if word not in stop_words]  # remove stopwords
    return " ".join(words)

df["cleaned"] = df["message"].apply(clean_text)

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df["cleaned"], df["label_num"], test_size=0.2, random_state=42
)

# 5. Convert text → TF-IDF vectors
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 6. Build the model (Logistic Regression)
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# 7. Make predictions
y_pred = model.predict(X_test_vec)

joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model saved successfully!")

# 8. Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 9. Try predicting your own messages
while True:
    msg = input("\nEnter a message to classify (or type 'exit'): ")
    if msg.lower() == "exit":
        break

    cleaned_msg = clean_text(msg)
    msg_vec = vectorizer.transform([cleaned_msg])
    pred = model.predict(msg_vec)[0]

    print("Prediction:", "SPAM ❌" if pred == 1 else "HAM ✔️")
