# flake8: noqa: E501
import gzip
import json
import os
import pickle

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


def load_data():
    """Load train and test datasets."""
    train_data = pd.read_csv("files/input/train_data.csv.zip")
    test_data = pd.read_csv("files/input/test_data.csv.zip")
    return train_data, test_data


def clean_data(df):
    """
    Paso 1: Limpieza de datos.
    - Renombrar columna "default payment next month" a "default"
    - Remover columna "ID"
    - Eliminar registros con información no disponible (EDUCATION=0, MARRIAGE=0)
    - Para EDUCATION, valores > 4 se agrupan en categoría "others" (4)
    """
    df = df.copy()
    df = df.rename(columns={"default payment next month": "default"})
    df = df.drop(columns=["ID"])

    # Eliminar registros con información no disponible
    df = df[df["EDUCATION"] != 0]
    df = df[df["MARRIAGE"] != 0]

    # Agrupar EDUCATION > 4 en categoría 4 (others)
    df["EDUCATION"] = df["EDUCATION"].apply(lambda x: 4 if x > 4 else x)

    return df


def split_data(df):
    """Paso 2: Dividir dataset en X e y."""
    x = df.drop(columns=["default"])
    y = df["default"]
    return x, y


def create_pipeline():
    """
    Paso 3: Crear pipeline de clasificación.
    - OneHotEncoder para variables categóricas
    - MinMaxScaler para variables numéricas
    - SelectKBest para selección de características
    - LogisticRegression para clasificación
    """
    categorical_features = ["SEX", "EDUCATION", "MARRIAGE"]
    numerical_features = [
        "LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", MinMaxScaler(), numerical_features),
        ],
        remainder="passthrough"
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("feature_selection", SelectKBest(score_func=f_classif)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    return pipeline


def optimize_hyperparameters(pipeline, x_train, y_train):
    """
    Paso 4: Optimizar hiperparámetros usando GridSearchCV.
    - 10 splits para validación cruzada
    - balanced_accuracy como métrica
    """
    param_grid = {
        "feature_selection__k": range(1, 30),
        "classifier__C": [0.001, 0.01, 0.1, 1, 10],
    }

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=10,
        scoring="balanced_accuracy",
        n_jobs=-1,
        refit=True,
    )

    grid_search.fit(x_train, y_train)

    return grid_search


def save_model(model):
    """Paso 5: Guardar modelo comprimido con gzip."""
    os.makedirs("files/models", exist_ok=True)
    with gzip.open("files/models/model.pkl.gz", "wb") as f:
        pickle.dump(model, f)


def calculate_metrics(model, x_train, y_train, x_test, y_test):
    """Paso 6 y 7: Calcular métricas y matrices de confusión."""
    os.makedirs("files/output", exist_ok=True)

    y_train_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)

    metrics = []

    # Métricas de entrenamiento
    train_metrics = {
        "type": "metrics",
        "dataset": "train",
        "precision": float(precision_score(y_train, y_train_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_train, y_train_pred)),
        "recall": float(recall_score(y_train, y_train_pred)),
        "f1_score": float(f1_score(y_train, y_train_pred)),
    }
    metrics.append(train_metrics)

    # Métricas de prueba
    test_metrics = {
        "type": "metrics",
        "dataset": "test",
        "precision": float(precision_score(y_test, y_test_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_test_pred)),
        "recall": float(recall_score(y_test, y_test_pred)),
        "f1_score": float(f1_score(y_test, y_test_pred)),
    }
    metrics.append(test_metrics)

    # Matriz de confusión de entrenamiento
    cm_train = confusion_matrix(y_train, y_train_pred)
    train_cm = {
        "type": "cm_matrix",
        "dataset": "train",
        "true_0": {"predicted_0": int(cm_train[0, 0]), "predicted_1": int(cm_train[0, 1])},
        "true_1": {"predicted_0": int(cm_train[1, 0]), "predicted_1": int(cm_train[1, 1])},
    }
    metrics.append(train_cm)

    # Matriz de confusión de prueba
    cm_test = confusion_matrix(y_test, y_test_pred)
    test_cm = {
        "type": "cm_matrix",
        "dataset": "test",
        "true_0": {"predicted_0": int(cm_test[0, 0]), "predicted_1": int(cm_test[0, 1])},
        "true_1": {"predicted_0": int(cm_test[1, 0]), "predicted_1": int(cm_test[1, 1])},
    }
    metrics.append(test_cm)

    # Guardar métricas en JSON (una línea por diccionario)
    with open("files/output/metrics.json", "w", encoding="utf-8") as f:
        for metric in metrics:
            f.write(json.dumps(metric) + "\n")


def main():
    """Ejecutar el pipeline completo."""
    # Paso 1: Cargar y limpiar datos
    train_data, test_data = load_data()
    train_data = clean_data(train_data)
    test_data = clean_data(test_data)

    # Paso 2: Dividir datasets
    x_train, y_train = split_data(train_data)
    x_test, y_test = split_data(test_data)

    # Paso 3: Crear pipeline
    pipeline = create_pipeline()

    # Paso 4: Optimizar hiperparámetros
    model = optimize_hyperparameters(pipeline, x_train, y_train)

    # Paso 5: Guardar modelo
    save_model(model)

    # Paso 6 y 7: Calcular y guardar métricas
    calculate_metrics(model, x_train, y_train, x_test, y_test)

    print("Pipeline completado exitosamente.")
    print(f"Mejores parámetros: {model.best_params_}")
    print(f"Mejor score: {model.best_score_:.4f}")


if __name__ == "__main__":
    main()
