import pickle
import tensorflow as tf

# Load preprocessed data


X_train, y_train = pickle.load(open("train_data.pkl", "rb"))
X_test, y_test = pickle.load(open("test_data.pkl", "rb"))


pickle.dump((X_test, y_test, sensitive_feature), open("test_data.pkl", "wb"))
# Dynamically detect input dimension from X_train
input_dim = X_train.shape[1]

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(input_dim,)),     
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(3, activation="softmax")  # 3 sentiment classes
])

model.compile(optimizer="adam", 
              loss="sparse_categorical_crossentropy", 
              metrics=["accuracy"])

model.fit(X_train, y_train, epochs=5, batch_size=32, validation_data=(X_test, y_test))

# Save trained model
model.save("sentiment_model.h5")
print("✅ Model trained and saved.")






# import pickle
# import tensorflow as tf
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from tensorflow.keras.preprocessing.text import Tokenizer 
# from tensorflow.keras.preprocessing.sequence import pad_sequences 
# from tensorflow.keras.layers import Embedding, LSTM, Dropout, Dense


# #  Load raw texts & labels
# texts = pickle.load(open("all_texts.pkl", "rb"))
# labels = pickle.load(open("all_labels.pkl", "rb"))

# #  Encode labels
# encoder = LabelEncoder()
# y = encoder.fit_transform(labels)
# pickle.dump(encoder, open("label_encoder.pkl", "wb"))

# #  Train-test split
# X_train, X_test, y_train, y_test = train_test_split(texts, y, test_size=0.2, random_state=42)

# #  Tokenization
# max_words = 5000     # only keep top 5000 words
# max_len = 100        # pad/cut each sequence to 100 tokens

# tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
# tokenizer.fit_on_texts(X_train)

# X_train_seq = tokenizer.texts_to_sequences(X_train)
# X_test_seq = tokenizer.texts_to_sequences(X_test)

# X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding="post")
# X_test_pad = pad_sequences(X_test_seq, maxlen=max_len, padding="post")

# pickle.dump(tokenizer, open("tokenizer.pkl", "wb"))

# # 5 Build LSTM model
# model = tf.keras.Sequential([
#     Embedding(input_dim=max_words, output_dim=128, input_length=max_len),  
#     LSTM(128, return_sequences=False),
#     Dropout(0.3),
#     Dense(3, activation="softmax")  # 3 classes: neg, neu, pos
# ])

# model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# # Train
# model.fit(X_train_pad, y_train, epochs=5, batch_size=32, validation_data=(X_test_pad, y_test))

# #  Save model
# model.save("sentiment_lstm.h5")
# print("✅ LSTM Model trained and saved.")
