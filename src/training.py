"""Entrenamiento de los diez experimentos de clasificación."""

from time import perf_counter

from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import MODEL_NAMES, RANDOM_STATE
from .evaluation import evaluar_experimento
from .preprocessing import construir_preprocesador, construir_smotenc


def construir_modelo(nombre_modelo: str):
    """Devuelve una instancia nueva y reproducible de cada algoritmo."""
    if nombre_modelo == "KNN":
        return KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            n_jobs=-1,
        )
    if nombre_modelo == "Logistic Regression":
        return LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
    if nombre_modelo == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
        )
    if nombre_modelo == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if nombre_modelo == "SVM":
        return SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            cache_size=1000,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Modelo no reconocido: {nombre_modelo}")


def construir_pipeline(nombre_modelo: str, usar_smotenc: bool) -> ImbPipeline:
    """Construye el pipeline de preprocesamiento, sobremuestreo y modelo."""
    pasos = []
    if usar_smotenc:
        pasos.append(("smotenc", construir_smotenc()))
    pasos.append(("preprocesamiento", construir_preprocesador()))
    pasos.append(("modelo", construir_modelo(nombre_modelo)))
    return ImbPipeline(steps=pasos)


def ejecutar_experimentos(
    X_train,
    y_train,
    X_test,
    y_test,
) -> list[dict]:
    """Entrena y evalúa los cinco modelos en los dos escenarios solicitados."""
    resultados = []
    escenarios = (("Ninguno", False), ("SMOTENC", True))

    for nombre_modelo in MODEL_NAMES:
        for tratamiento, usar_smotenc in escenarios:
            print(f"\nEntrenando {nombre_modelo} | Tratamiento: {tratamiento}...")
            pipeline = construir_pipeline(nombre_modelo, usar_smotenc)

            inicio = perf_counter()
            pipeline.fit(X_train, y_train)
            tiempo_entrenamiento = perf_counter() - inicio

            resultado = evaluar_experimento(
                pipeline=pipeline,
                X_test=X_test,
                y_test=y_test,
                nombre_modelo=nombre_modelo,
                tratamiento=tratamiento,
            )
            resultado["pipeline"] = pipeline
            resultado["tiempo_entrenamiento_s"] = float(tiempo_entrenamiento)
            resultados.append(resultado)

            metricas = resultado["metricas"]
            print(
                f"  Accuracy={metricas['Accuracy']:.4f} | "
                f"Precision={metricas['Precision']:.4f} | "
                f"Recall={metricas['Recall']:.4f} | "
                f"F1={metricas['F1-Score']:.4f} | "
                f"ROC-AUC={metricas['ROC-AUC']:.4f} | "
                f"PR-AUC={metricas['PR-AUC']:.4f} | "
                f"tiempo={tiempo_entrenamiento:.2f}s"
            )

    return resultados
