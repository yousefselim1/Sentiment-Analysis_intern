from pymongo import MongoClient
import random
import config

# Connect
client = MongoClient(config.MONGO_URI)
db = client["twitter_db"]
collection = db["tweets"]
balanced_collection = db["tweets_balanced"]

# Get counts
counts = {doc["_id"]: doc["count"] for doc in collection.aggregate([
    {"$group": {"_id": "$label", "count": {"$sum": 1}}}
])}
print("Class counts:", counts)

# Minority size
min_count = min(counts.values())
print("Balancing dataset to:", min_count, "per class")

# Collect balanced data
balanced = []
for label in counts.keys():
    docs = list(collection.find({"label": label}))
    if len(docs) > min_count:
        docs = random.sample(docs, min_count)  # downsample
    balanced.extend(docs)

# Save to new collection
balanced_collection.drop()
balanced_collection.insert_many(balanced)

print("✅ Balanced dataset saved to 'tweets_balanced'")
print("Final size:", len(balanced))
