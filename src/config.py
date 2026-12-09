"""Configuración central, rutas y constantes del proyecto."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# --- Datos -----------------------------------------------------------------
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

DATA_PATH = RAW_DIR / "DataSet4.xlsx"
SHEET_NAME = "Produccion"
PREDICT_PATH = PROCESSED_DIR / "dsPredict.csv"
PREDICTIONS_PATH = PROCESSED_DIR / "predicciones.csv"

# --- Artefactos y evidencias -----------------------------------------------
RESULTS_DIR = BASE_DIR / "reports"
PLOTS_DIR = RESULTS_DIR / "graficos"
METRICS_PATH = RESULTS_DIR / "metrics.json"
DRIFT_PATH = RESULTS_DIR / "drift.json"
MONITORING_LOG_PATH = RESULTS_DIR / "monitoring" / "predicciones.jsonl"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
MODEL_VERSION = "1.0.0"

# --- Frontend ---------------------------------------------------------------
FRONTEND_DIR = BASE_DIR / "frontend"

# --- Modelado ---------------------------------------------------------------
TARGET = "producto_defectuoso"
POSITIVE_LABEL = 1
RANDOM_STATE = 42
TEST_SIZE = 0.20
# Umbral de decisión: probabilidad mínima para clasificar como defectuoso.
THRESHOLD = 0.50

CATEGORICAL_COLS = [
    "linea_produccion",
    "turno",
    "experiencia_operador",
]

NUMERIC_COLS = [
    "temperatura_c",
    "presion_bar",
    "velocidad_unidades_h",
    "humedad_pct",
    "vibracion_mm_s",
    "horas_operacion_maquina",
    "dias_desde_mantenimiento",
]

FEATURES = CATEGORICAL_COLS + NUMERIC_COLS

# --- Contrato de datos -------------------------------------------------------
ALLOWED_CATEGORIES = {
    "linea_produccion": ["L1", "L2", "L3", "L4"],
    "turno": ["Manana", "Tarde", "Noche"],
    "experiencia_operador": ["Nuevo", "Intermedio", "Experimentado"],
}

# Rangos físicamente razonables (mínimo, máximo) de cada variable numérica.
NUMERIC_RANGES = {
    "temperatura_c": (0.0, 150.0),
    "presion_bar": (0.0, 15.0),
    "velocidad_unidades_h": (0.0, 400.0),
    "humedad_pct": (0.0, 100.0),
    "vibracion_mm_s": (0.0, 20.0),
    "horas_operacion_maquina": (0.0, 20000.0),
    "dias_desde_mantenimiento": (0.0, 1000.0),
}

MODEL_NAMES = [
    "KNN",
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "SVM",
]

TREATMENTS = ["Ninguno", "SMOTENC"]

METRICAS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC",
    "PR-AUC",
]


def crear_directorios() -> None:
    """Crea las carpetas de salida si no existen."""
    for ruta in (RESULTS_DIR, PLOTS_DIR, MODELS_DIR, PROCESSED_DIR):
        ruta.mkdir(parents=True, exist_ok=True)
