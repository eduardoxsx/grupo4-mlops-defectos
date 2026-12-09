"""Cálculo de métricas, consolidación de resultados y selección del modelo."""

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import (
    CATEGORICAL_COLS,
    METRICAS,
    MODEL_NAMES,
    MODEL_PATH,
    MODEL_VERSION,
    MODELS_DIR,
    NUMERIC_COLS,
    POSITIVE_LABEL,
    RANDOM_STATE,
    RESULTS_DIR,
    TARGET,
    THRESHOLD,
    TREATMENTS,
)


def _obtener_scores(pipeline, X: pd.DataFrame) -> np.ndarray:
    """Obtiene scores continuos para ROC/PR, usando probabilidades si existen."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, POSITIVE_LABEL]
    if hasattr(pipeline, "decision_function"):
        return pipeline.decision_function(X)
    raise AttributeError("El pipeline no expone predict_proba ni decision_function.")


def evaluar_experimento(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    nombre_modelo: str,
    tratamiento: str,
) -> dict:
    """Evalúa un experimento sobre el conjunto de prueba original."""
    y_pred = pipeline.predict(X_test)
    y_score = _obtener_scores(pipeline, X_test)

    matriz = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matriz.ravel()

    metricas = {
        "Modelo": nombre_modelo,
        "Tratamiento": tratamiento,
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(
            precision_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "Recall": float(
            recall_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "F1-Score": float(
            f1_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "ROC-AUC": float(roc_auc_score(y_test, y_score)),
        "PR-AUC": float(average_precision_score(y_test, y_score)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

    reporte = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Conforme (0)", "Defectuoso (1)"],
        digits=4,
        zero_division=0,
    )

    precision_clase, recall_clase, f1_clase, soporte_clase = (
        precision_recall_fscore_support(
            y_test,
            y_pred,
            labels=[0, 1],
            zero_division=0,
        )
    )

    metricas_clase = []
    for indice, clase in enumerate((0, 1)):
        metricas_clase.append(
            {
                "Modelo": nombre_modelo,
                "Tratamiento": tratamiento,
                "Clase": clase,
                "Precision": float(precision_clase[indice]),
                "Recall": float(recall_clase[indice]),
                "F1-Score": float(f1_clase[indice]),
                "Support": int(soporte_clase[indice]),
                "Accuracy": metricas["Accuracy"],
                "ROC-AUC": metricas["ROC-AUC"],
                "PR-AUC": metricas["PR-AUC"],
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
            }
        )

    return {
        "metricas": metricas,
        "metricas_clase": metricas_clase,
        "y_pred": y_pred,
        "y_score": y_score,
        "matriz_confusion": matriz,
        "reporte": reporte,
    }


def consolidar_resultados(resultados: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convierte los resultados en las tablas comparativa y detallada."""
    comparacion = pd.DataFrame([resultado["metricas"] for resultado in resultados])
    comparacion = comparacion[
        ["Modelo", "Tratamiento", *METRICAS]
    ].reset_index(drop=True)

    metricas_long = pd.DataFrame(
        [
            metrica
            for resultado in resultados
            for metrica in resultado["metricas_clase"]
        ]
    )

    return comparacion, metricas_long


def calcular_delta_smotenc(comparacion: pd.DataFrame) -> pd.DataFrame:
    """Calcula la diferencia de cada métrica entre SMOTENC y el escenario base."""
    filas = []
    for modelo in MODEL_NAMES:
        base = comparacion[
            (comparacion["Modelo"] == modelo)
            & (comparacion["Tratamiento"] == "Ninguno")
        ]
        smotenc = comparacion[
            (comparacion["Modelo"] == modelo)
            & (comparacion["Tratamiento"] == "SMOTENC")
        ]
        if base.empty or smotenc.empty:
            continue

        base = base.iloc[0]
        smotenc = smotenc.iloc[0]
        fila = {"Modelo": modelo}
        for metrica in METRICAS:
            fila[f"{metrica}_Ninguno"] = float(base[metrica])
            fila[f"{metrica}_SMOTENC"] = float(smotenc[metrica])
            fila[f"Delta_{metrica}"] = float(smotenc[metrica] - base[metrica])
        filas.append(fila)

    return pd.DataFrame(filas)


def guardar_resultados(
    comparacion: pd.DataFrame,
    metricas_long: pd.DataFrame,
    resultados: list[dict],
) -> pd.DataFrame:
    """Guarda las tablas CSV, los reportes y el análisis de deltas."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    comparacion.to_csv(
        RESULTS_DIR / "comparacion_modelos.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metricas_long.to_csv(
        RESULTS_DIR / "metricas_modelos.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with (RESULTS_DIR / "reportes_clasificacion.txt").open(
        "w", encoding="utf-8"
    ) as archivo:
        for resultado in resultados:
            metricas = resultado["metricas"]
            archivo.write("=" * 80 + "\n")
            archivo.write(
                f"{metricas['Modelo']} | Tratamiento: {metricas['Tratamiento']}\n"
            )
            archivo.write("=" * 80 + "\n")
            archivo.write(resultado["reporte"] + "\n\n")

    delta = calcular_delta_smotenc(comparacion)
    delta.to_csv(
        RESULTS_DIR / "delta_smotenc.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return delta


def obtener_mejores(comparacion: pd.DataFrame) -> dict[str, pd.Series]:
    """Identifica el mejor experimento para cada métrica solicitada."""
    return {
        metrica: comparacion.loc[comparacion[metrica].idxmax()]
        for metrica in METRICAS
    }


def seleccionar_mejor_modelo(comparacion: pd.DataFrame) -> pd.Series:
    """Selecciona el mejor modelo priorizando F1, Recall y PR-AUC."""
    ordenado = comparacion.sort_values(
        ["F1-Score", "Recall", "PR-AUC", "Precision"],
        ascending=False,
    )
    return ordenado.iloc[0]


def guardar_mejor_modelo(
    resultados: list[dict], mejor: pd.Series
) -> Path:
    """Guarda el pipeline completo del modelo seleccionado."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    mejor_resultado = next(
        resultado
        for resultado in resultados
        if resultado["metricas"]["Modelo"] == mejor["Modelo"]
        and resultado["metricas"]["Tratamiento"] == mejor["Tratamiento"]
    )

    paquete = {
        "pipeline": mejor_resultado["pipeline"],
        "modelo": mejor["Modelo"],
        "tratamiento": mejor["Tratamiento"],
        "metricas": mejor_resultado["metricas"],
        "matriz_confusion": mejor_resultado["matriz_confusion"],
        "columnas_categoricas": CATEGORICAL_COLS,
        "columnas_numericas": NUMERIC_COLS,
        "variable_objetivo": TARGET,
        "clase_positiva": POSITIVE_LABEL,
        "random_state": RANDOM_STATE,
        "version": MODEL_VERSION,
        "umbral": THRESHOLD,
        "fecha_entrenamiento": datetime.now(timezone.utc).isoformat(),
    }

    ruta = MODEL_PATH
    joblib.dump(paquete, ruta)
    return ruta


def _formatear_metrica(valor: float) -> str:
    return f"{valor:.4f}"


def generar_conclusiones(
    comparacion: pd.DataFrame,
    delta: pd.DataFrame,
    mejores: dict[str, pd.Series],
    mejor_principal: pd.Series,
) -> Path:
    """Genera conclusiones basadas exclusivamente en los resultados obtenidos."""
    lineas = []
    lineas.append("=" * 80)
    lineas.append("CONCLUSIONES DEL PROYECTO - GRUPO 4")
    lineas.append("=" * 80)
    lineas.append("")
    lineas.append("Mejores experimentos por métrica:")
    for metrica in METRICAS:
        fila = mejores[metrica]
        lineas.append(
            f"  - Mejor {metrica}: {fila['Modelo']} con tratamiento "
            f"{fila['Tratamiento']} ({_formatear_metrica(fila[metrica])})"
        )

    lineas.append("")
    lineas.append(
        "Modelo recomendado según F1-Score (desempate por Recall y PR-AUC): "
        f"{mejor_principal['Modelo']} con tratamiento {mejor_principal['Tratamiento']}."
    )
    lineas.append(
        f"  Accuracy={_formatear_metrica(mejor_principal['Accuracy'])}, "
        f"Precision={_formatear_metrica(mejor_principal['Precision'])}, "
        f"Recall={_formatear_metrica(mejor_principal['Recall'])}, "
        f"F1-Score={_formatear_metrica(mejor_principal['F1-Score'])}, "
        f"ROC-AUC={_formatear_metrica(mejor_principal['ROC-AUC'])}, "
        f"PR-AUC={_formatear_metrica(mejor_principal['PR-AUC'])}."
    )

    lineas.append("")
    lineas.append("Efecto de SMOTENC por algoritmo:")
    for _, fila in delta.iterrows():
        lineas.append(
            f"  - {fila['Modelo']}: "
            f"Delta_Accuracy={fila['Delta_Accuracy']:+.4f}, "
            f"Delta_Precision={fila['Delta_Precision']:+.4f}, "
            f"Delta_Recall={fila['Delta_Recall']:+.4f}, "
            f"Delta_F1-Score={fila['Delta_F1-Score']:+.4f}, "
            f"Delta_ROC-AUC={fila['Delta_ROC-AUC']:+.4f}, "
            f"Delta_PR-AUC={fila['Delta_PR-AUC']:+.4f}"
        )

    mejoras_f1 = int((delta["Delta_F1-Score"] > 0).sum())
    mejoras_recall = int((delta["Delta_Recall"] > 0).sum())
    lineas.append("")
    lineas.append(
        f"SMOTENC mejoró el F1-Score en {mejoras_f1} de {len(delta)} algoritmos "
        f"y el Recall en {mejoras_recall} de {len(delta)} algoritmos."
    )

    lineas.append("")
    lineas.append("Interpretación para el contexto industrial:")
    lineas.append(
        "  La clase positiva es el producto defectuoso (clase 1). Por ello, el "
        "Recall indica qué proporción de defectos se detecta y la Precision indica "
        "cuántas alertas son realmente defectos. El F1-Score equilibra ambas."
    )
    lineas.append(
        "  Accuracy no es suficiente: con aproximadamente 87.19% de productos "
        "conformes, un modelo que siempre prediga 'conforme' tendría una Accuracy "
        "alta pero un Recall de 0 para los defectuosos."
    )
    lineas.append(
        "  Para una implementación real se recomienda priorizar el Recall y el "
        "F1-Score de la clase defectuosa, revisando además la Precision para "
        "controlar el costo de las falsas alarmas."
    )

    ruta = RESULTS_DIR / "conclusiones.txt"
    ruta.write_text("\n".join(lineas), encoding="utf-8")
    print("\n" + "\n".join(lineas))
    return ruta
