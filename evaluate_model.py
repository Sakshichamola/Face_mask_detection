import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import sys
import os

# Allow importing from parent directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.dataset_loader import load_data

# Load and preprocess data
X, y = load_data('./dataset/images', './dataset/labels.csv')
X = np.array(X) / 255.0
y = to_categorical(y)

# Use only test set (20% split)
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Load trained model
model = load_model('./model/face_mask_detector.keras')

# Predict
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

# Generate evaluation metrics
report = classification_report(y_true, y_pred, target_names=["No Mask", "Mask"])
print("Classification Report:\n", report)
