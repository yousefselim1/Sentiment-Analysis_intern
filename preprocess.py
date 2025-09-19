import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from pymongo import MongoClient
import config

client = MongoClient(config.MONGO_URI)
db = client["twitter_db"]
collection = db["tweets_balanced"]


texts, labels = [], []
for doc in collection.find():
    if "clean_text" in doc and "label" in doc:
        texts.append(doc["clean_text"])
        labels.append(doc["label"])

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(texts).toarray()
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

encoder = LabelEncoder()
y = encoder.fit_transform(labels)
pickle.dump(encoder, open("label_encoder.pkl", "wb"))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
pickle.dump((X_train, y_train), open("train_data.pkl", "wb"))
pickle.dump((X_test, y_test), open("test_data.pkl", "wb"))
# Save raw texts and labels for advanced models (LSTM, DistilBERT, etc.)
pickle.dump(texts, open("all_texts.pkl", "wb"))
pickle.dump(labels, open("all_labels.pkl", "wb"))



print(f"Saved {len(texts)} texts and {len(labels)} labels for advanced training.")



print("✅ Preprocessing done. Data & vectorizer saved.")
