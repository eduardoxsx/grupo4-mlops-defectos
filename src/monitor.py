"""Monitoreo: registro de predicciones y detección de drift con PSI.

Uso:

    python -m src.monitor

Compara la distribución de los datos de entrenamiento (referencia) contra el
lote de inferencia y, si existen, contra las predicciones registradas por la
API. Escribe el resultado en reports/drift.json.

Interpretación del PSI:
    < 0.10        estable
    0.10 a 0.25   revisar
    > 0.25        drift significativo
"""

import json
import sys
from datetime import datetime, timezone

from .config import (
    CATEGORICAL_COLS,
    DRIFT_PATH,
    MONITORING_LOG_PATH,
    NUMERIC_COLS,
    PREDICT_PATH,
)

LOG_PATH = MONITORING_LOG_PATH
PSI_REVISAR = 0.10
PSI_DRIFT = 0.25
MIN_REGISTROS_PRODUCCION = 30
EPSILON = 1e-6


def log_prediction(inputs, result):
    """Agrega una predicción servida por la API al registro de monitoreo."""
    LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    event = {
        "fecha": datetime.now(timezone.utc).isoformat(),
        "entrada": inputs,
        "resultado": result
    }

    with open(LOG_PATH, "a", encoding="utf-8") as file:
        file.write(
            json.dumps(event, ensure_ascii=False) + "\n"
        )


def interpretar_psi(psi: float) -> str:
    if psi < PSI_REVISAR:
        return "estable"
    if psi <= PSI_DRIFT:
        return "revisar"
    return "drift significativo"


def _psi(esperado, actual) -> float:
    """PSI entre dos vectores de proporciones alineados."""
    import numpy as np

    esperado = np.clip(np.asarray(esperado, dtype=float), EPSILON, None)
    actual = np.clip(np.asarray(actual, dtype=float), EPSILON, None)
    return float(np.sum((actual - esperado) * np.log(actual / esperado)))


def psi_numerico(referencia, actual, bins: int = 10) -> float:
    """PSI de una variable numérica usando deciles de la referencia."""
    import numpy as np

    cortes = np.unique(np.quantile(referencia, np.linspace(0, 1, bins + 1)))
    if len(cortes) < 3:
        return 0.0
    cortes[0], cortes[-1] = -np.inf, np.inf

    prop_ref = np.histogram(referencia, bins=cortes)[0] / len(referencia)
    prop_act = np.histogram(actual, bins=cortes)[0] / len(actual)
    return _psi(prop_ref, prop_act)


def psi_categorico(referencia, actual) -> float:
    """PSI de una variable categórica usando la proporción de cada categoría."""
    categorias = sorted(set(referencia.unique()) | set(actual.unique()))
    prop_ref = referencia.value_counts(normalize=True).reindex(categorias, fill_value=0)
    prop_act = actual.value_counts(normalize=True).reindex(categorias, fill_value=0)
    return _psi(prop_ref.values, prop_act.values)


def calcular_drift(referencia, actual) -> dict:
    """Calcula el PSI de cada variable y un resumen del estado general."""
    variables = {}

    for col in NUMERIC_COLS:
        psi = psi_numerico(
            referencia[col].astype(float).values,
            actual[col].astype(float).values,
        )
        variables[col] = {
            "tipo": "numerica",
            "psi": round(psi, 6),
            "estado": interpretar_psi(psi),
        }

    for col in CATEGORICAL_COLS:
        psi = psi_categorico(referencia[col].astype(str), actual[col].astype(str))
        variables[col] = {
            "tipo": "categorica",
            "psi": round(psi, 6),
            "estado": interpretar_psi(psi),
        }

    psi_maximo = max(v["psi"] for v in variables.values())
    return {
        "filas_referencia": int(len(referencia)),
        "filas_actuales": int(len(actual)),
        "psi_maximo": psi_maximo,
        "estado_general": interpretar_psi(psi_maximo),
        "requiere_reentrenamiento": bool(psi_maximo > PSI_DRIFT),
        "variables": variables,
    }


def cargar_registro_produccion():
    """Devuelve las entradas registradas por la API como DataFrame (o None)."""
    import pandas as pd

    if not LOG_PATH.exists():
        return None

    entradas = []
    with open(LOG_PATH, encoding="utf-8") as file:
        for linea in file:
            linea = linea.strip()
            if not linea:
                continue
            try:
                entradas.append(json.loads(linea)["entrada"])
            except (json.JSONDecodeError, KeyError):
                continue

    if not entradas:
        return None
    return pd.DataFrame(entradas)


def main() -> int:
    import pandas as pd

    from . import eda, preprocessing

    if not PREDICT_PATH.exists():
        print(
            f"ERROR: no existe {PREDICT_PATH}. "
            "Ejecute primero: python -m src.train"
        )
        return 1

    df = eda.cargar_datos()
    X, y = preprocessing.separar_xy(df)
    X_train, _, _, _ = preprocessing.dividir_datos(X, y)
    lote = pd.read_csv(PREDICT_PATH)

    reporte = {
        "fecha": datetime.now(timezone.utc).isoformat(),
        "umbrales": {"revisar": PSI_REVISAR, "drift_significativo": PSI_DRIFT},
        "lote_inferencia": calcular_drift(X_train, lote),
    }

    produccion = cargar_registro_produccion()
    if produccion is not None and len(produccion) >= MIN_REGISTROS_PRODUCCION:
        reporte["produccion_api"] = calcular_drift(X_train, produccion)
    else:
        reporte["produccion_api"] = {
            "nota": (
                "Aún no hay suficientes predicciones registradas por la API "
                f"(mínimo {MIN_REGISTROS_PRODUCCION})."
            ),
            "registros": 0 if produccion is None else int(len(produccion)),
        }

    DRIFT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DRIFT_PATH.write_text(
        json.dumps(reporte, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    resumen = reporte["lote_inferencia"]
    print("MONITOREO DE DRIFT (PSI) - entrenamiento vs. lote de inferencia")
    for nombre, info in resumen["variables"].items():
        print(f"  {nombre:<28} PSI={info['psi']:.4f}  {info['estado']}")
    print(f"PSI máximo: {resumen['psi_maximo']:.4f} -> {resumen['estado_general']}")
    print(f"Reporte guardado en: {DRIFT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
