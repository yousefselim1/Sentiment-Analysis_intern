import pickle
import tensorflow as tf
from lime.lime_text import LimeTextExplainer
import numpy as np

# Load model + tokenizer
model = tf.keras.models.load_model("sentiment_lstm.h5")
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))

class_names = ["negative", "neutral", "positive"]

# Wrapper for predictions
def predict_proba(texts):
    seq = tokenizer.texts_to_sequences(texts)
    seq_pad = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=100, padding="post")
    return model.predict(seq_pad)

# Initialize explainer
explainer = LimeTextExplainer(class_names=class_names)

# Pick one text
text = "I hated this movie, it was awful."
exp = explainer.explain_instance(text, predict_proba, num_features=10)

# Show explanation
exp.show_in_notebook(text=True)

# Save to HTML file
# exp.save_to_file("lime_explanation.html")
# print("✅ Explanation saved to lime_explanation.html. Open it in your browser.")


import matplotlib.pyplot as plt

fig = exp.as_pyplot_figure()
plt.savefig("lime_explanation.png")
plt.close()
print("✅ Saved LIME plot as lime_explanation.png")
