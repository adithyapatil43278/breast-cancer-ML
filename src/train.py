# src/train.py

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import tensorflow as tf
import joblib
import os

def train_knn(x_train, y_train):
    knn_model = KNeighborsClassifier()
    knn_model.fit(x_train, y_train)
    os.makedirs("models", exist_ok=True)  # Creates the folder if not already there
    joblib.dump(knn_model, "models/knn_model.pkl")


def train_nb(x_train, y_train):
    nb_model = GaussianNB()
    nb_model.fit(x_train, y_train)
    os.makedirs("models", exist_ok=True)
    joblib.dump(nb_model, "models/nb_model.pkl")


def train_nn(x_train, y_train):
    nn_model = tf.keras.models.Sequential([
        tf.keras.layers.Dense(64),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(16),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(8),
        tf.keras.layers.Activation('relu'),

        tf.keras.layers.Dense(1, activation='sigmoid')  # For binary classification
    ])
    nn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    history = nn_model.fit(x_train, y_train, epochs=100, batch_size=64, validation_split=0.2, verbose=0)

    os.makedirs("models", exist_ok=True)
    nn_model.save("models/nn_model.h5")  # Saves model in .h5 format (TensorFlow)