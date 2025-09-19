import re
from pymongo import MongoClient
from textblob import TextBlob
import config

client = MongoClient(config.MONGO_URI)
db = client["twitter_db"]
collection = db["tweets"]

def clean_tweet(tweet):
    tweet = re.sub(r"http\S+", "", tweet)
    tweet = re.sub(r"@\w+", "", tweet)
    tweet = re.sub(r"#\w+", "", tweet)
    tweet = re.sub(r"[^A-Za-z\s]", "", tweet)
    return tweet.lower().strip()

for doc in collection.find():
    if "full_text" in doc:
        cleaned = clean_tweet(doc["full_text"])
        polarity = TextBlob(cleaned).sentiment.polarity
        if polarity > 0.1:
            label = "positive"
        elif polarity < -0.1:
            label = "negative"
        else:
            label = "neutral"

        collection.update_one(
            {"_id": doc["_id"]},
            {"$set": {"clean_text": cleaned, "label": label}}
        )

print("✅ Tweets cleaned and labeled.")
