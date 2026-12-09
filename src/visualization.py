"""Visualizaciones comparativas del proyecto."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .config import METRICAS, PLOTS_DIR, TREATMENTS

sns.set_theme(style="whitegrid", context="notebook")

PALETA_TRATAMIENTOS = {"Ninguno": "#6C757D", "SMOTENC": "#E76F51"}
ETIQUETAS_CLASES = ["Conforme (0)", "Defectuoso (1)"]

ARCHIVOS_METRICAS = {
    "Accuracy": "08_comparacion_accuracy.png",
    "Precision": "09_comparacion_precision.png",
    "Recall": "10_comparacion_recall.png",
    "F1-Score": "11_comparacion_f1.png",
    "ROC-AUC": "12_comparacion_roc_auc.png",
    "PR-AUC": "13_comparacion_pr_auc.png",
}

ARCHIVOS_CONFUSION = {
    "F1-Score": ("14_matriz_confusion_mejor_f1.png", "F1-Score"),
    "Recall": ("15_matriz_confusion_mejor_recall.png", "Recall"),
    "Precision": ("16_matriz_confusion_mejor_precision.png", "Precision"),
    "Accuracy": ("17_matriz_confusion_mejor_accuracy.png", "Accuracy"),
    "PR-AUC": ("18_matriz_confusion_mejor_pr_auc.png", "PR-AUC"),
}


def _guardar_figura(fig: plt.Figure, nombre_archivo: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / nombre_archivo, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _buscar_resultado(resultados: list[dict], modelo: str, tratamiento: str) -> dict:
    return next(
        resultado
        for resultado in resultados
        if resultado["metricas"]["Modelo"] == modelo
        and resultado["metricas"]["Tratamiento"] == tratamiento
    )


def plot_distribucion_clases_smotenc(
    y_train: pd.Series, y_resampled: pd.Series
) -> None:
    """Compara la distribución del train antes y después de SMOTENC."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    conjuntos = [
        ("Antes de SMOTENC (train)", pd.Series(y_train)),
        ("Después de SMOTENC (train)", pd.Series(y_resampled)),
    ]

    for ax, (titulo, valores) in zip(axes, conjuntos):
        conteo = valores.value_counts().sort_index()
        cantidades = [int(conteo.get(0, 0)), int(conteo.get(1, 0))]
        total = sum(cantidades)
        sns.barplot(
            x=ETIQUETAS_CLASES,
            y=cantidades,
            hue=ETIQUETAS_CLASES,
            palette=["#2E86AB", "#D1495B"],
            legend=False,
            ax=ax,
        )
        ax.set_title(titulo)
        ax.set_xlabel("Clase")
        ax.set_ylabel("Cantidad de registros")
        ax.set_ylim(0, max(cantidades) * 1.2)
        for indice, valor in enumerate(cantidades):
            ax.text(
                indice,
                valor,
                f"{valor:,}\n({valor / total:.2%})",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle("Distribución de clases antes y después de SMOTENC", fontsize=14)
    fig.tight_layout()
    _guardar_figura(fig, "07_distribucion_clases_smotenc.png")


def plot_comparacion_metricas(
    comparacion: pd.DataFrame, metrica: str, nombre_archivo: str
) -> None:
    """Genera un gráfico de barras comparando una métrica entre experimentos."""
    fig, ax = plt.subplots(figsize=(13, 5.5))
    sns.barplot(
        data=comparacion,
        x="Modelo",
        y=metrica,
        hue="Tratamiento",
        hue_order=TREATMENTS,
        palette=PALETA_TRATAMIENTOS,
        ax=ax,
    )
    ax.set_title(f"Comparación de {metrica} entre modelos y tratamientos", fontsize=14)
    ax.set_xlabel("Modelo")
    ax.set_ylabel(metrica)
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Tratamiento", loc="lower right")
    for contenedor in ax.containers:
        ax.bar_label(contenedor, fmt="%.3f", padding=2, fontsize=8)
    fig.tight_layout()
    _guardar_figura(fig, nombre_archivo)


def plot_matriz_confusion(
    matriz: np.ndarray, titulo: str, nombre_archivo: str
) -> None:
    """Genera y guarda una matriz de confusión."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=ETIQUETAS_CLASES,
        yticklabels=ETIQUETAS_CLASES,
        ax=ax,
    )
    ax.set_title(titulo, fontsize=12)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Valor real")
    fig.tight_layout()
    _guardar_figura(fig, nombre_archivo)


def plot_curvas_roc(resultados: list[dict], y_test: pd.Series) -> None:
    """Genera las curvas ROC de los diez experimentos, separadas por escenario."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for ax, tratamiento in zip(axes, TREATMENTS):
        for resultado in resultados:
            if resultado["metricas"]["Tratamiento"] != tratamiento:
                continue
            fpr, tpr, _ = roc_curve(y_test, resultado["y_score"])
            auc = roc_auc_score(y_test, resultado["y_score"])
            ax.plot(
                fpr,
                tpr,
                linewidth=1.8,
                label=f"{resultado['metricas']['Modelo']} (AUC={auc:.3f})",
            )

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Azar")
        ax.set_title(f"Curvas ROC - Tratamiento: {tratamiento}")
        ax.set_xlabel("Tasa de falsos positivos")
        ax.set_ylabel("Tasa de verdaderos positivos")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3)

    fig.suptitle("Curvas ROC de los experimentos", fontsize=14)
    fig.tight_layout()
    _guardar_figura(fig, "19_curvas_roc.png")


def plot_curvas_precision_recall(
    resultados: list[dict], y_test: pd.Series
) -> None:
    """Genera las curvas Precision-Recall de los diez experimentos."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for ax, tratamiento in zip(axes, TREATMENTS):
        for resultado in resultados:
            if resultado["metricas"]["Tratamiento"] != tratamiento:
                continue
            precision, recall, _ = precision_recall_curve(
                y_test, resultado["y_score"]
            )
            ap = average_precision_score(y_test, resultado["y_score"])
            ax.plot(
                recall,
                precision,
                linewidth=1.8,
                label=f"{resultado['metricas']['Modelo']} (AP={ap:.3f})",
            )

        ax.set_title(f"Curvas Precision-Recall - Tratamiento: {tratamiento}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3)

    fig.suptitle("Curvas Precision-Recall de los experimentos", fontsize=14)
    fig.tight_layout()
    _guardar_figura(fig, "20_curvas_precision_recall.png")


def plot_delta_smotenc(delta: pd.DataFrame) -> None:
    """Muestra el cambio de métricas al aplicar SMOTENC."""
    metricas_delta = [
        "Delta_Accuracy",
        "Delta_Precision",
        "Delta_Recall",
        "Delta_F1-Score",
        "Delta_ROC-AUC",
        "Delta_PR-AUC",
    ]
    datos = delta.melt(
        id_vars="Modelo",
        value_vars=metricas_delta,
        var_name="Metrica",
        value_name="Delta",
    )
    datos["Metrica"] = datos["Metrica"].str.replace("Delta_", "", regex=False)

    fig, ax = plt.subplots(figsize=(14, 6))
    sns.barplot(
        data=datos,
        x="Modelo",
        y="Delta",
        hue="Metrica",
        ax=ax,
    )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Efecto de SMOTENC: diferencia respecto al escenario sin SMOTE", fontsize=14)
    ax.set_xlabel("Modelo")
    ax.set_ylabel("Diferencia de la métrica")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Métrica", fontsize=8, loc="best")
    fig.tight_layout()
    _guardar_figura(fig, "21_delta_smotenc.png")


def generar_graficos_comparativos(
    comparacion: pd.DataFrame,
    resultados: list[dict],
    y_test: pd.Series,
    delta: pd.DataFrame,
) -> None:
    """Genera todas las visualizaciones posteriores al entrenamiento."""
    for metrica in METRICAS:
        plot_comparacion_metricas(
            comparacion,
            metrica,
            ARCHIVOS_METRICAS[metrica],
        )

    for metrica, (nombre_archivo, etiqueta) in ARCHIVOS_CONFUSION.items():
        fila = comparacion.loc[comparacion[metrica].idxmax()]
        resultado = _buscar_resultado(
            resultados,
            fila["Modelo"],
            fila["Tratamiento"],
        )
        titulo = (
            f"Mejor {etiqueta}: {fila['Modelo']} ({fila['Tratamiento']})\n"
            f"{metrica}={fila[metrica]:.4f}"
        )
        plot_matriz_confusion(
            resultado["matriz_confusion"],
            titulo,
            nombre_archivo,
        )

    plot_curvas_roc(resultados, y_test)
    plot_curvas_precision_recall(resultados, y_test)
    plot_delta_smotenc(delta)
