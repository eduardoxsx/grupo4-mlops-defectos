"""Análisis exploratorio de datos del dataset de producción."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import (
    CATEGORICAL_COLS,
    DATA_PATH,
    FEATURES,
    NUMERIC_COLS,
    PLOTS_DIR,
    SHEET_NAME,
    TARGET,
)

sns.set_theme(style="whitegrid", context="notebook")

PALETTE_CLASES = {0: "#2E86AB", 1: "#D1495B"}
COLORES_CLASES = [PALETTE_CLASES[0], PALETTE_CLASES[1]]
ETIQUETAS_CLASES = ["Conforme (0)", "Defectuoso (1)"]


def cargar_datos() -> pd.DataFrame:
    """Carga la hoja de producción y normaliza los tipos de las categóricas."""
    df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)
    df.columns = [str(columna).strip() for columna in df.columns]

    requeridas = set(FEATURES + [TARGET])
    faltantes = requeridas - set(df.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas requeridas en el Excel: {sorted(faltantes)}")

    for columna in CATEGORICAL_COLS:
        df[columna] = df[columna].astype("object")

    return df


def resumen_general(df: pd.DataFrame) -> str:
    """Construye y devuelve un resumen textual del dataset."""
    lineas = []
    lineas.append("=" * 80)
    lineas.append("ANÁLISIS EXPLORATORIO DE DATOS")
    lineas.append("=" * 80)
    lineas.append(f"Dimensiones: {df.shape[0]:,} filas x {df.shape[1]} columnas")
    lineas.append("")
    lineas.append("Primeros registros:")
    lineas.append(df.head().to_string())
    lineas.append("")
    lineas.append("Tipos de datos:")
    lineas.append(df.dtypes.to_string())
    lineas.append("")
    lineas.append("Valores nulos por columna:")
    lineas.append(df.isna().sum().to_string())
    lineas.append("")
    lineas.append(f"Registros duplicados: {int(df.duplicated().sum()):,}")
    lineas.append("")
    lineas.append("Estadísticas descriptivas (variables numéricas):")
    lineas.append(df[NUMERIC_COLS].describe().T.round(4).to_string())
    lineas.append("")
    lineas.append("Distribución de la variable objetivo:")
    conteo = df[TARGET].value_counts().sort_index()
    porcentaje = df[TARGET].value_counts(normalize=True).sort_index()
    for clase in (0, 1):
        lineas.append(
            f"  Clase {clase}: {int(conteo.get(clase, 0)):,} "
            f"({porcentaje.get(clase, 0):.2%})"
        )
    lineas.append("")
    lineas.append("Valores únicos de variables categóricas:")
    for columna in CATEGORICAL_COLS:
        valores = sorted(df[columna].dropna().unique().tolist())
        lineas.append(f"  {columna}: {valores}")
    lineas.append("")
    lineas.append("Tasa de productos defectuosos por variable categórica:")
    for columna in CATEGORICAL_COLS:
        tasas = df.groupby(columna)[TARGET].mean().sort_values(ascending=False)
        for categoria, tasa in tasas.items():
            lineas.append(f"  {columna} = {categoria}: {tasa:.2%}")
    lineas.append("")
    lineas.append("Correlación de variables numéricas con el objetivo:")
    correlaciones = (
        df[NUMERIC_COLS + [TARGET]]
        .corr()[TARGET]
        .drop(TARGET)
        .sort_values(ascending=False)
    )
    lineas.append(correlaciones.round(4).to_string())
    return "\n".join(lineas)


def _guardar_figura(fig: plt.Figure, nombre_archivo: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / nombre_archivo, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_distribucion_clases(df: pd.DataFrame) -> None:
    """Genera un gráfico de barras y un pastel para la variable objetivo."""
    conteo = df[TARGET].value_counts().sort_index()
    valores = [int(conteo.get(0, 0)), int(conteo.get(1, 0))]
    total = sum(valores)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(
        x=ETIQUETAS_CLASES,
        y=valores,
        hue=ETIQUETAS_CLASES,
        palette=COLORES_CLASES,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Distribución de clases")
    axes[0].set_xlabel("Clase")
    axes[0].set_ylabel("Cantidad de productos")
    for indice, valor in enumerate(valores):
        axes[0].text(
            indice,
            valor,
            f"{valor:,}\n({valor / total:.2%})",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axes[0].set_ylim(0, max(valores) * 1.18)

    axes[1].pie(
        valores,
        labels=ETIQUETAS_CLASES,
        autopct="%1.2f%%",
        colors=COLORES_CLASES,
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    axes[1].set_title("Proporción de clases")

    fig.suptitle("Variable objetivo: producto_defectuoso", fontsize=14)
    fig.tight_layout()
    _guardar_figura(fig, "01_distribucion_clases_original.png")


def plot_variables_numericas(df: pd.DataFrame) -> None:
    """Genera histogramas para cada variable numérica."""
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    axes = axes.ravel()

    for ax, columna in zip(axes, NUMERIC_COLS):
        sns.histplot(
            data=df,
            x=columna,
            bins=30,
            kde=True,
            color="#2E86AB",
            ax=ax,
        )
        ax.set_title(f"Distribución de {columna}", fontsize=11)
        ax.set_xlabel(columna)
        ax.set_ylabel("Frecuencia")

    for ax in axes[len(NUMERIC_COLS) :]:
        ax.axis("off")

    fig.suptitle("Distribución de variables numéricas", fontsize=15)
    fig.tight_layout()
    _guardar_figura(fig, "02_distribucion_variables_numericas.png")


def plot_variables_categoricas(df: pd.DataFrame) -> None:
    """Genera diagramas de barras de frecuencia para las categóricas."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    for ax, columna in zip(axes, CATEGORICAL_COLS):
        orden = df[columna].value_counts().index
        sns.countplot(
            data=df,
            x=columna,
            order=orden,
            color="#2E86AB",
            ax=ax,
        )
        ax.set_title(f"Frecuencia de {columna}", fontsize=11)
        ax.set_xlabel(columna)
        ax.set_ylabel("Cantidad de registros")
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Distribución de variables categóricas", fontsize=15)
    fig.tight_layout()
    _guardar_figura(fig, "03_distribucion_categoricas.png")


def plot_tasa_defectuosos_por_categoria(df: pd.DataFrame) -> None:
    """Genera la tasa de defectuosos para cada categoría."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    for ax, columna in zip(axes, CATEGORICAL_COLS):
        tasas = df.groupby(columna)[TARGET].mean().sort_values(ascending=False)
        sns.barplot(
            x=tasas.index,
            y=tasas.values,
            color="#D1495B",
            ax=ax,
        )
        ax.set_title(f"Tasa de defectuosos por {columna}", fontsize=11)
        ax.set_xlabel(columna)
        ax.set_ylabel("Proporción de defectuosos")
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylim(0, max(tasas.values) * 1.25)
        for indice, valor in enumerate(tasas.values):
            ax.text(
                indice,
                valor,
                f"{valor:.2%}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle("Relación entre variables categóricas y productos defectuosos", fontsize=15)
    fig.tight_layout()
    _guardar_figura(fig, "04_tasa_defectuosos_por_categoria.png")


def plot_matriz_correlacion(df: pd.DataFrame) -> None:
    """Genera la matriz de correlación de variables numéricas y objetivo."""
    correlacion = df[NUMERIC_COLS + [TARGET]].corr()

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        correlacion,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Matriz de correlación: variables numéricas y objetivo", fontsize=14)
    fig.tight_layout()
    _guardar_figura(fig, "05_matriz_correlacion.png")


def plot_boxplots_por_clase(df: pd.DataFrame) -> None:
    """Compara la distribución de cada variable numérica según la clase."""
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    axes = axes.ravel()

    for ax, columna in zip(axes, NUMERIC_COLS):
        sns.boxplot(
            data=df,
            x=TARGET,
            y=columna,
            hue=TARGET,
            palette=PALETTE_CLASES,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{columna} según clase", fontsize=11)
        ax.set_xlabel("Clase")
        ax.set_ylabel(columna)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(ETIQUETAS_CLASES)

    for ax in axes[len(NUMERIC_COLS) :]:
        ax.axis("off")

    fig.suptitle("Variables numéricas según producto conforme/defectuoso", fontsize=15)
    fig.tight_layout()
    _guardar_figura(fig, "06_boxplots_numericas_por_clase.png")


def run_eda(df: pd.DataFrame) -> str:
    """Ejecuta el EDA completo, imprime el resumen y genera los gráficos."""
    resumen = resumen_general(df)
    print(resumen)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_distribucion_clases(df)
    plot_variables_numericas(df)
    plot_variables_categoricas(df)
    plot_tasa_defectuosos_por_categoria(df)
    plot_matriz_correlacion(df)
    plot_boxplots_por_clase(df)

    print(f"\nGráficos EDA guardados en: {PLOTS_DIR}")
    return resumen
