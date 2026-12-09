"""Entrenamiento completo: valida, entrena 10 experimentos y genera el objeto.

Uso:

    python -m src.train

Genera:
    models/model.joblib            Pipeline completo (preprocesamiento + modelo)
    reports/metrics.json           Métricas del modelo seleccionado
    reports/comparacion_modelos.csv y demás evidencias de evaluación
    data/processed/dsPredict.csv   Registros reservados para inferencia por lote
"""

import json
from datetime import datetime, timezone

from . import eda, evaluation, preprocessing, training, visualization
from .config import (
    METRICS_PATH,
    MODEL_VERSION,
    PREDICT_PATH,
    RESULTS_DIR,
    THRESHOLD,
    crear_directorios,
)
from .data_validation import validar_o_fallar


def guardar_metricas_json(mejor_principal, y_train, y_test, ruta_modelo) -> None:
    """Guarda la evidencia de evaluación del modelo seleccionado."""
    metricas = {
        "modelo": str(mejor_principal["Modelo"]),
        "tratamiento": str(mejor_principal["Tratamiento"]),
        "version": MODEL_VERSION,
        "umbral": THRESHOLD,
        "fecha_entrenamiento": datetime.now(timezone.utc).isoformat(),
        "accuracy": round(float(mejor_principal["Accuracy"]), 4),
        "precision": round(float(mejor_principal["Precision"]), 4),
        "recall": round(float(mejor_principal["Recall"]), 4),
        "f1": round(float(mejor_principal["F1-Score"]), 4),
        "roc_auc": round(float(mejor_principal["ROC-AUC"]), 4),
        "pr_auc": round(float(mejor_principal["PR-AUC"]), 4),
        "filas_train": int(len(y_train)),
        "filas_test": int(len(y_test)),
        "artefacto": ruta_modelo.name,
    }
    METRICS_PATH.write_text(
        json.dumps(metricas, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    crear_directorios()

    print("=" * 80)
    print("PROYECTO FINAL MACHINE LEARNING - GRUPO 4")
    print("Predicción de productos defectuosos")
    print("=" * 80)

    df = eda.cargar_datos()

    # Fail fast: no se entrena con datos que incumplen el contrato.
    validar_o_fallar(df, require_target=True, nombre="dataset de entrenamiento")
    print("Contrato de datos: OK")

    resumen_eda = eda.run_eda(df)
    (RESULTS_DIR / "eda_resumen.txt").write_text(resumen_eda, encoding="utf-8")

    X, y = preprocessing.separar_xy(df)
    X_train, X_test, y_train, y_test = preprocessing.dividir_datos(X, y)

    # El 20% de prueba queda como lote para la inferencia y el monitoreo.
    X_test.to_csv(PREDICT_PATH, index=False, encoding="utf-8")

    resumen_split = preprocessing.resumen_split(y_train, y_test)
    print("\n" + "=" * 80)
    print("DIVISIÓN DE DATOS")
    print("=" * 80)
    print(resumen_split)
    (RESULTS_DIR / "resumen_split.txt").write_text(resumen_split, encoding="utf-8")

    y_train_smotenc = preprocessing.obtener_distribucion_smotenc(X_train, y_train)
    conteo_smotenc = y_train_smotenc.value_counts().sort_index()
    print(
        "\nDistribución del conjunto de entrenamiento después de SMOTENC: "
        f"clase 0={int(conteo_smotenc.get(0, 0)):,}, "
        f"clase 1={int(conteo_smotenc.get(1, 0)):,}"
    )
    visualization.plot_distribucion_clases_smotenc(y_train, y_train_smotenc)

    print("\n" + "=" * 80)
    print("ENTRENAMIENTO Y EVALUACIÓN DE LOS 10 EXPERIMENTOS")
    print("=" * 80)
    resultados = training.ejecutar_experimentos(
        X_train,
        y_train,
        X_test,
        y_test,
    )

    comparacion, metricas_long = evaluation.consolidar_resultados(resultados)
    delta = evaluation.guardar_resultados(comparacion, metricas_long, resultados)

    mejores = evaluation.obtener_mejores(comparacion)
    mejor_principal = evaluation.seleccionar_mejor_modelo(comparacion)
    ruta_modelo = evaluation.guardar_mejor_modelo(resultados, mejor_principal)
    guardar_metricas_json(mejor_principal, y_train, y_test, ruta_modelo)

    visualization.generar_graficos_comparativos(
        comparacion,
        resultados,
        y_test,
        delta,
    )
    ruta_conclusiones = evaluation.generar_conclusiones(
        comparacion,
        delta,
        mejores,
        mejor_principal,
    )

    print("\n" + "=" * 80)
    print("TABLA COMPARATIVA DE LOS 10 EXPERIMENTOS")
    print("=" * 80)
    print(comparacion.to_string(index=False))

    print("\n" + "=" * 80)
    print("ARCHIVOS GENERADOS")
    print("=" * 80)
    print(f"Modelo seleccionado:    {ruta_modelo}")
    print(f"Métricas (JSON):        {METRICS_PATH}")
    print(f"Comparación de modelos: {RESULTS_DIR / 'comparacion_modelos.csv'}")
    print(f"Métricas detalladas:    {RESULTS_DIR / 'metricas_modelos.csv'}")
    print(f"Reportes:               {RESULTS_DIR / 'reportes_clasificacion.txt'}")
    print(f"Conclusiones:           {ruta_conclusiones}")
    print(f"Gráficos:               {RESULTS_DIR / 'graficos'}")
    print(f"Lote para inferencia:   {PREDICT_PATH}")


if __name__ == "__main__":
    main()
