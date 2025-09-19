import pickle
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Load model and test data
model = tf.keras.models.load_model("sentiment_model.h5")
X_test, y_test = pickle.load(open("test_data.pkl", "rb"))
encoder = pickle.load(open("label_encoder.pkl", "rb"))

# Predictions
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# Metrics
print("📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

print("📉 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))









