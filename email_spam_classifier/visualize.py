import joblib
import matplotlib.pyplot as plt

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

names = vectorizer.get_feature_names_out()
coefs = model.coef_[0]

top = sorted(zip(coefs,names))[-10:]
words=[x[1] for x in top]
vals=[x[0] for x in top]

plt.figure()
plt.barh(words,vals)
plt.title("Top Spam Words")
plt.show()