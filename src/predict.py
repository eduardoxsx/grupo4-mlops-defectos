"""Inferencia por lote.

Uso:

    python -m src.predict

Lee data/processed/dsPredict.csv (generado por el entrenamiento) y escribe
data/processed/predicciones.csv con la probabilidad y la clase predicha.
"""

import sys

import pandas as pd

from .config import PREDICT_PATH, PREDICTIONS_PATH
from .data_validation import validar_o_fallar
from .inference import FEATURES, load_model, predict_records


def main() -> int:
    if not PREDICT_PATH.exists():
        print(
            f"ERROR: no existe {PREDICT_PATH}. "
            "Ejecute primero: python -m src.train"
        )
        return 1

    datos = pd.read_csv(PREDICT_PATH)

    try:
        validar_o_fallar(datos, require_target=False, nombre="lote de inferencia")
        bundle = load_model()
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 1

    resultados = predict_records(bundle, datos[FEATURES].to_dict(orient="records"))

    salida = datos.copy()
    salida["probabilidad_defecto"] = [
        round(r.get("probabilidad_defecto", float("nan")), 6) for r in resultados
    ]
    salida["prediccion_defecto"] = [r["prediccion"] for r in resultados]

    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    salida.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8")

    total = len(salida)
    defectuosos = int(salida["prediccion_defecto"].sum())
    print(f"Modelo: {bundle.get('modelo')} ({bundle.get('tratamiento')}) "
          f"v{bundle.get('version')} | umbral={bundle.get('umbral')}")
    print(f"Registros procesados: {total:,}")
    print(f"Predichos como defectuosos: {defectuosos:,} ({defectuosos / total:.2%})")
    print(f"Predicciones guardadas en: {PREDICTIONS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
