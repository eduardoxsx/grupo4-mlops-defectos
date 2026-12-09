"""Servicio FastAPI: sirve el modelo y el FrontEnd del proyecto.

    python -m uvicorn src.api:app --reload

    http://localhost:8000/        FrontEnd
    http://localhost:8000/docs    Swagger
    http://localhost:8000/health  Estado del servicio
"""

import csv
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .config import (
    ALLOWED_CATEGORIES,
    DRIFT_PATH,
    FRONTEND_DIR,
    METRICS_PATH,
    NUMERIC_RANGES,
    RESULTS_DIR,
)
from .data_validation import validate_record
from .inference import load_model, predict_records
from .monitor import log_prediction

EJEMPLO = {
    "linea_produccion": "L1",
    "turno": "Manana",
    "temperatura_c": 75.0,
    "presion_bar": 5.2,
    "velocidad_unidades_h": 130.0,
    "humedad_pct": 50.0,
    "vibracion_mm_s": 1.8,
    "horas_operacion_maquina": 1200,
    "dias_desde_mantenimiento": 30,
    "experiencia_operador": "Intermedio",
}


class ProductInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": EJEMPLO},
    )

    linea_produccion: str
    turno: str
    temperatura_c: float
    presion_bar: float
    velocidad_unidades_h: float
    humedad_pct: float
    vibracion_mm_s: float
    horas_operacion_maquina: float
    dias_desde_mantenimiento: float
    experiencia_operador: str


class BatchInput(BaseModel):
    registros: list[ProductInput] = Field(
        min_length=1,
        max_length=500
    )


@asynccontextmanager
async def lifespan(app: FastAPI):

    try:
        app.state.bundle = load_model()
        app.state.model_error = None

    except Exception as exc:
        app.state.bundle = None
        app.state.model_error = str(exc)

    yield


app = FastAPI(
    title="Grupo 4 - Producción",
    description="API de predicción de productos defectuosos",
    version="1.0.0",
    lifespan=lifespan
)

app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_DIR / "static"),
    name="static",
)


def _leer_json(ruta):
    if not ruta.exists():
        return None
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _leer_comparacion():
    """Lee la tabla comparativa de los 10 experimentos, si existe."""
    ruta = RESULTS_DIR / "comparacion_modelos.csv"
    if not ruta.exists():
        return []

    filas = []
    with open(ruta, encoding="utf-8-sig", newline="") as archivo:
        for fila in csv.DictReader(archivo):
            registro = {}
            for clave, valor in fila.items():
                try:
                    registro[clave] = round(float(valor), 4)
                except (TypeError, ValueError):
                    registro[clave] = valor
            filas.append(registro)
    return filas


@app.get("/", include_in_schema=False)
def home():
    """FrontEnd del proyecto."""
    return FileResponse(
        FRONTEND_DIR / "index.html",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api")
def info():

    return {
        "proyecto": "Grupo 4 - Producción",
        "objetivo": "Predicción de productos defectuosos",
        "documentacion": "/docs"
    }


@app.get("/health")
def health():

    if app.state.bundle is None:
        raise HTTPException(
            status_code=503,
            detail=app.state.model_error
        )

    return {
        "estado": "Funcionando",
        "modelo": app.state.bundle.get("modelo"),
        "tratamiento": app.state.bundle.get("tratamiento"),
        "version_modelo": app.state.bundle.get("version"),
    }


@app.get("/model-info")
def model_info():
    """Datos del modelo en servicio, su contrato de entrada y sus métricas."""
    if app.state.bundle is None:
        raise HTTPException(
            status_code=503,
            detail=app.state.model_error
        )

    bundle = app.state.bundle

    return {
        "modelo": bundle.get("modelo"),
        "tratamiento": bundle.get("tratamiento"),
        "version_modelo": bundle.get("version"),
        "umbral": bundle.get("umbral"),
        "fecha_entrenamiento": bundle.get("fecha_entrenamiento"),
        "metricas": bundle.get("metricas"),
        "categorias": ALLOWED_CATEGORIES,
        "rangos": {
            columna: {"min": minimo, "max": maximo}
            for columna, (minimo, maximo) in NUMERIC_RANGES.items()
        },
        "ejemplo": EJEMPLO,
        "comparacion": _leer_comparacion(),
        "evaluacion": _leer_json(METRICS_PATH),
    }


@app.get("/drift")
def drift():
    """Último reporte de drift (PSI) generado por `python -m src.monitor`."""
    reporte = _leer_json(DRIFT_PATH)

    if reporte is None:
        raise HTTPException(
            status_code=404,
            detail="Aún no se ha generado el reporte de drift."
        )

    return reporte


def ejecutar_predicciones(records):

    if app.state.bundle is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo no está disponible."
        )

    try:
        clean_records = [
            validate_record(record)
            for record in records
        ]

        results = predict_records(
            app.state.bundle,
            clean_records
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        )

    for inputs, result in zip(clean_records, results):
        try:
            log_prediction(inputs, result)
        except OSError:
            # El monitoreo nunca debe tumbar una predicción.
            pass

    return results


@app.post("/predict")
def predict(payload: ProductInput):

    result = ejecutar_predicciones([
        payload.model_dump()
    ])

    return result[0]


@app.post("/predict/batch")
def predict_batch(payload: BatchInput):

    results = ejecutar_predicciones([
        item.model_dump()
        for item in payload.registros
    ])

    return {
        "total": len(results),
        "predicciones": results
    }
