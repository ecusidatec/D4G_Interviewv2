import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from src.utils import load_or_make_dataset, print_class_balance


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Se imputa y escala todo el dataset para estandarizar datos
    y evitar discrepancias entre train y test.
    """
    X = df.drop(columns=["Class"]).copy()
    y = df["Class"].astype(int).copy()

    # Imputación y escalado
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X) 

    scaler = StandardScaler(with_mean=True)
    X_scaled = scaler.fit_transform(X_imputed) 

    X_proc = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

    if "Amount" in X_proc.columns:
        X_proc["Amount_log"] = np.log1p(df["Amount"].fillna(df["Amount"].median()))

    # Guardar transformadores para deploy
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(imputer, "outputs/pre_imputer.pkl")
    joblib.dump(scaler, "outputs/pre_scaler.pkl")

    return X_proc, y


def quick_cv_estimate(X, y, seed=42):
    """
    Estimación de performance con KFold y accuracy.
    """
    model = DecisionTreeClassifier(random_state=seed)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed) 
    scores = cross_val_score(model, X, y, cv=kf, scoring="accuracy")
    return scores.mean(), scores.std()


def fit_and_report(X, y, seed=42):
    """
    Entrena en train y reporta en test. El conjunto test se toma tras el preprocesamiento
    para evitar duplicar transformadores
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, shuffle=True
    )

    clf = DecisionTreeClassifier(random_state=seed)
    clf.fit(X_train, y_train)

    # Accuracy
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Normalización de la matriz de confusión
    cm = confusion_matrix(y_test, y_pred, normalize="all")

    # Reporte
    report = classification_report(y_test, y_pred, digits=4, zero_division=0)
    return clf, acc, cm, report


def main():
    print("# Cargando dataset")
    df = load_or_make_dataset("data/tarea1/creditcard.csv")
    print("Shape:", df.shape)
    print_class_balance(df["Class"].values)

    print("\n# Preprocesando (imputación + escalado)")
    X_proc, y = prepare_features(df)

    print("\n# Estimación rápida por CV")
    cv_mean, cv_std = quick_cv_estimate(X_proc, y)
    print(f"CV accuracy (5-fold, mean±std): {cv_mean:.5f} ± {cv_std:.5f}")

    print("\n# Train/Test split y evaluación final")
    model, acc, cm, report = fit_and_report(X_proc, y)
    print(f"Test accuracy: {acc:.5f}")
    print("Confusion matrix:\n", cm)
    print("Classification report:\n", report)

    # Guardado de artefactos
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(model, "outputs/modelA.pkl")
    pd.DataFrame({"y_true": y}).to_csv("outputs/y_full.csv", index=False)

    print("\n✅ Modelo entrenado y evaluado. Métrica: accuracy.")


if __name__ == "__main__":
    main()
