# src/evaluate.py

import joblib
import tensorflow as tf
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

def evaluate_knn(X_test, y_test):
    model = joblib.load("models/knn_model.pkl")
    y_pred = model.predict(X_test)
    print("\n--- KNN Model Report ---")
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred))


def evaluate_nb(X_test, y_test):
    model = joblib.load("models/nb_model.pkl")
    y_pred = model.predict(X_test)
    print("\n--- Naive Bayes Model Report ---")
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred))


def evaluate_nn(X_test, y_test):
    model = tf.keras.models.load_model("models/nn_model.h5")
    y_pred = (model.predict(X_test) > 0.5).astype("int32")
    print("\n--- Neural Network Report ---")
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred))
