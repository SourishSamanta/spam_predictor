from flask import Flask, request, jsonify, render_template
import joblib
import nltk
from nltk.corpus import stopwords
import string

nltk.download('stopwords')

app = Flask(__name__)

# Load saved model
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def clean_text(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    words = text.split()
    stop_words = stopwords.words("english")
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    message = data["message"]

    cleaned = clean_text(message)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]

    return jsonify({
        "prediction": "Spam" if prediction == 1 else "Ham"
    })

if __name__ == "__main__":
    app.run(debug=True)
