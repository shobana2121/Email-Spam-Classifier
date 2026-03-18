import joblib

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
spam_keywords = [
    "free money", "win money", "win free", "lottery",
    "congratulations", "won prize", "claim", "urgent",
    "click link", "limited offer"
]
print("Model loaded. Type email text.\n")

while True:
    msg = input("Enter email (or exit): ")

    if msg.lower() == "exit":
        break
    text = msg.lower()

    # Rule-based check
    for word in spam_keywords:
        if word in text:
            print("🚨 SPAM (keyword detected)")
            break
    else:
        # ML prediction
        msg_vec = vectorizer.transform([text])
        result = model.predict(msg_vec)

        if result[0] == 1:
            print("🚨 SPAM (ML)")
        else:
            print("✅ HAM")
