"""Carga del objeto serializado y predicción sobre registros."""

import joblib
import pandas as pd

from .config import MODEL_PATH, MODEL_VERSION, THRESHOLD

FEATURES = [
    "linea_produccion",
    "turno",
    "temperatura_c",
    "presion_bar",
    "velocidad_unidades_h",
    "humedad_pct",
    "vibracion_mm_s",
    "horas_operacion_maquina",
    "dias_desde_mantenimiento",
    "experiencia_operador",
]


def load_model(path=MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {path}. "
            "Ejecute primero: python -m src.train"
        )

    bundle = joblib.load(path)

    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError(
            "El archivo no contiene el pipeline esperado."
        )

    bundle.setdefault("version", MODEL_VERSION)
    bundle.setdefault("umbral", THRESHOLD)

    return bundle


def prepare_input(records):
    if not records:
        raise ValueError("Debe proporcionar al menos un registro.")

    data = pd.DataFrame(records)

    missing = [col for col in FEATURES if col not in data.columns]
    extra = [col for col in data.columns if col not in FEATURES]

    if missing or extra:
        raise ValueError(
            f"Columnas faltantes: {missing}. "
            f"Columnas adicionales: {extra}."
        )

    return data[FEATURES]


def predict_records(bundle, records):
    data = prepare_input(records)

    pipeline = bundle["pipeline"]
    umbral = float(bundle.get("umbral", THRESHOLD))
    version = str(bundle.get("version", MODEL_VERSION))

    probabilities = None

    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(data)[:, 1]
        # La clase se decide con el umbral guardado junto al modelo.
        predictions = (probabilities >= umbral).astype(int)
    else:
        predictions = pipeline.predict(data)

    results = []

    for i, prediction in enumerate(predictions):
        result = {
            "prediccion": int(prediction),
            "clasificacion": (
                "Defectuoso"
                if int(prediction) == 1
                else "Conforme"
            )
        }

        if probabilities is not None:
            result["probabilidad_defecto"] = float(probabilities[i])

        result["umbral"] = umbral
        result["version_modelo"] = version

        results.append(result)

    return results
