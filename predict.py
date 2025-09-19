import tensorflow as tf
import pickle

model = tf.keras.models.load_model("sentiment_model.h5")
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
encoder = pickle.load(open("label_encoder.pkl", "rb"))

def predict_sentiment(tweet):
    X = vectorizer.transform([tweet]).toarray()
    prediction = model.predict(X)
    sentiment = encoder.inverse_transform([prediction.argmax()])[0]
    return sentiment

tweet = "I hate this new song, it’s bad!"
print(f"Tweet sentiment: {predict_sentiment(tweet)}")
