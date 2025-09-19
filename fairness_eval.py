import pickle
import numpy as np
import tensorflow as tf
from fairlearn.metrics import MetricFrame, selection_rate
from sklearn.metrics import accuracy_score, f1_score

# Load test data
X_test, y_test, sensitive_feature = pickle.load(open("test_data.pkl", "rb"))
# 👆 ensure test_data.pkl stores (X_test, y_test, sensitive_feature)

# Load model
model = tf.keras.models.load_model("sentiment_model.h5")

# Predict
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# Metrics
metrics = {
    "accuracy": accuracy_score,
    "f1": f1_score,
    "selection_rate": selection_rate
}

# Fairness evaluation
mf = MetricFrame(
    metrics=metrics,
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=sensitive_feature
)

print("\nOverall Metrics:")
print(mf.overall)

print("\nFairness by Group:")
print(mf.by_group)
