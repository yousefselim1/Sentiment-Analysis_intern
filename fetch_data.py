import requests
from pymongo import MongoClient
import config
import json
import time

# MongoDB connection
connection_string = "mongodb://syousefshawky:yousefselim@sentimentanalysis.ilot8t2.mongodb.net/?retryWrites=true&w=majority&authSource=admin"
client = MongoClient(connection_string)
db = client["twitter_db"]
collection = db["tweets"]

# Fetch tweets from RapidAPI
url = f"https://{config.TWITTER_API_HOST}/search/"
headers = {
    "x-rapidapi-key": config.RAPIDAPI_KEY,
    "x-rapidapi-host": config.TWITTER_API_HOST
}

# Search query (kept same for sentiment analysis)
querystring = {
    "query": "(exciting or ambitous or AI )",
    "section": "top",     # can also try "latest"
    "limit": 49           # max allowed per page
}

print("🔍 Fetching tweets...")

total_new = 0
pages_to_fetch = 40  # fetch up to 20 pages ≈ ~1000 tweets

for page in range(1, pages_to_fetch + 1):
    response = requests.get(url, headers=headers, params=querystring)
    data = response.json()

    print(f"📄 Page {page} - Top-level keys: {list(data.keys())}")

    tweets = []
    try:
        instructions = data["data"]["search_by_raw_query"]["search_timeline"]["timeline"]["instructions"]
        for instruction in instructions:
            if "entries" in instruction:
                for entry in instruction["entries"]:
                    if entry.get("entryId", "").startswith("tweet-"):
                        tweet_result = (
                            entry.get("content", {})
                            .get("itemContent", {})
                            .get("tweet_results", {})
                            .get("result", {})
                        )
                        legacy = tweet_result.get("legacy", {})
                        if legacy:
                            tweet_data = {
                                "id": legacy.get("id_str"),
                                "created_at": legacy.get("created_at"),
                                "full_text": legacy.get("full_text"),
                                "user_id": legacy.get("user_id_str"),
                                "favorite_count": legacy.get("favorite_count"),
                                "retweet_count": legacy.get("retweet_count"),
                                "lang": legacy.get("lang")
                            }
                            tweets.append(tweet_data)
    except KeyError as e:
        print(f"⚠️ Could not navigate response JSON (missing key: {e}).")

    # Insert only new tweets (skip duplicates)
    new_tweets = []
    for t in tweets:
        if not collection.find_one({"id": t["id"]}):  # check by tweet ID
            new_tweets.append(t)

    if new_tweets:
        result = collection.insert_many(new_tweets)
        print(f"✅ Page {page}: Inserted {len(result.inserted_ids)}/{len(tweets)} new tweets")
        total_new += len(result.inserted_ids)
    else:
        print(f"⚠️ Page {page}: No new tweets to insert")

    # small delay to avoid API rate limits
    time.sleep(1)

print(f"🎉 Done! Collected {total_new} new tweets (unique).")
