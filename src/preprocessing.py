"""División de datos, preprocesamiento y configuración de SMOTENC."""

import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)


def separar_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa las variables predictoras de la variable objetivo."""
    X = df.drop(columns=[TARGET]).copy()
    y = df[TARGET].astype(int).copy()
    return X, y


def dividir_datos(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Realiza la división estratificada 80/20 antes de cualquier sobremuestreo."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def construir_preprocesador() -> ColumnTransformer:
    """Crea el preprocesamiento común para los escenarios con y sin SMOTENC."""
    return ColumnTransformer(
        transformers=[
            (
                "categoricas",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
            (
                "numericas",
                StandardScaler(),
                NUMERIC_COLS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def construir_smotenc() -> SMOTENC:
    """Configura SMOTENC para las tres variables categóricas del dataset."""
    return SMOTENC(
        categorical_features=CATEGORICAL_COLS,
        random_state=RANDOM_STATE,
        sampling_strategy="auto",
        k_neighbors=5,
    )


def obtener_distribucion_smotenc(
    X_train: pd.DataFrame, y_train: pd.Series
) -> pd.Series:
    """Obtiene la distribución de clases del train tras aplicar SMOTENC.

    Se usa únicamente para la visualización del sobremuestreo. El conjunto
    de prueba nunca se incluye en esta operación.
    """
    smote = construir_smotenc()
    _, y_resampled = smote.fit_resample(X_train, y_train)
    return pd.Series(y_resampled, name=TARGET)


def resumen_split(y_train: pd.Series, y_test: pd.Series) -> str:
    """Devuelve un resumen textual de la distribución de train y test."""
    lineas = []
    for nombre, y in (("Entrenamiento", y_train), ("Prueba", y_test)):
        conteo = pd.Series(y).value_counts().sort_index()
        total = len(y)
        lineas.append(
            f"{nombre}: {total:,} registros | "
            f"Clase 0: {int(conteo.get(0, 0)):,} ({conteo.get(0, 0) / total:.2%}) | "
            f"Clase 1: {int(conteo.get(1, 0)):,} ({conteo.get(1, 0) / total:.2%})"
        )
    return "\n".join(lineas)
