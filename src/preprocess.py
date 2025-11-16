# src/preprocess.py

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def load_and_preprocess(path):
    cols = ["ID", "Diagnosis", "radius1", "texture1", "perimeter1", "area1", "smoothness1", "compactness1", "concavity1", "concavity pts1", "symmetry1", "fractal dimensions1", "radius2", "texture2", "perimeter2", "area2", "smoothness2", "compactness2", "concavity2", "concavity pts2", "symmetry2", "fractal dimensions2", "radius3", "texture3", "perimeter3", "area3", "smoothness3", "compactness3", "concavity3", "concavity pts3", "symmetry3", "fractal dimensions3"]
    df = pd.read_csv(path, names = cols)
    df["Diagnosis"] = LabelEncoder().fit_transform(df["Diagnosis"])

    x = df.drop(columns = ["Diagnosis", "ID"])
    y = df["Diagnosis"]
    x_train_unscaled, x_test_unscaled, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_unscaled)
    x_test = scaler.transform(x_test_unscaled)

    sm = SMOTE()
    x_train_res, y_train_res = sm.fit_resample(x_test, y_test)
    return x_train_res, x_test, y_train_res, y_test