# Predicción de productos defectuosos · Grupo 4

Proyecto de **MLOps y Producción** — Universidad Modular Abierta (UMA).

Flujo reproducible que valida los datos de una línea de producción, entrena un
clasificador binario (producto conforme / defectuoso), genera el objeto
serializado, lo sirve mediante una API con FrontEnd, lo empaqueta en Docker, lo
prueba en CI y monitorea el drift de los datos.

## Estructura

```
├── data/
│   ├── raw/                 # Datos originales (DataSet4.xlsx)
│   └── processed/           # Lote de inferencia y predicciones
├── models/                  # Objeto serializado (model.joblib)
├── reports/                 # Métricas, gráficos y drift
├── src/
│   ├── data_validation.py   # Contrato de datos
│   ├── train.py             # Entrenamiento y generación del objeto
│   ├── predict.py           # Inferencia por lote
│   ├── api.py               # Servicio FastAPI (API + FrontEnd)
│   ├── monitor.py           # Monitoreo PSI
│   └── ...                  # eda, preprocessing, training, evaluation, visualization, inference
├── frontend/                # FrontEnd (HTML, CSS y JavaScript)
├── tests/                   # Pruebas automatizadas
├── presentacion/            # Presentación del proyecto
├── .github/workflows/ci.yml # CI
├── Dockerfile
├── Makefile
├── render.yaml              # Despliegue en Render
└── requirements.txt
```

## Paso a paso

```powershell
# 1. Entorno virtual y dependencias
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# 2. Validar el contrato de datos
python -m src.data_validation

# 3. Entrenar (10 experimentos) y generar models/model.joblib
python -m src.train

# 4. Inferencia por lote -> data/processed/predicciones.csv
python -m src.predict

# 5. Pruebas
pytest

# 6. API + FrontEnd
python -m uvicorn src.api:app --reload

# 7. Monitoreo de drift -> reports/drift.json
python -m src.monitor
```

Con `make` instalado: `make validate`, `make train`, `make predict`, `make test`,
`make api`, `make monitor`.

## API

| Método | Ruta             | Descripción                                        |
|--------|------------------|----------------------------------------------------|
| GET    | `/`              | FrontEnd                                           |
| GET    | `/docs`          | Documentación Swagger                              |
| GET    | `/health`        | Estado del servicio y versión del modelo           |
| GET    | `/model-info`    | Modelo en servicio, métricas y contrato de entrada |
| POST   | `/predict`       | Predicción de un registro                          |
| POST   | `/predict/batch` | Predicción de hasta 500 registros                  |
| GET    | `/drift`         | Último reporte de drift (PSI)                      |

Objeto JSON para `POST /predict`:

```json
{
  "linea_produccion": "L1",
  "turno": "Manana",
  "temperatura_c": 75.0,
  "presion_bar": 5.2,
  "velocidad_unidades_h": 130.0,
  "humedad_pct": 50.0,
  "vibracion_mm_s": 1.8,
  "horas_operacion_maquina": 1200,
  "dias_desde_mantenimiento": 30,
  "experiencia_operador": "Intermedio"
}
```

Respuesta: clase, probabilidad, umbral y versión del modelo. Un error `422`
indica que falta un campo o que un tipo, categoría o rango no cumple el contrato.

## Modelo

Se entrenan 5 algoritmos (KNN, Regresión Logística, Árbol de Decisión, Random
Forest y SVM) con y sin SMOTENC. Se selecciona el de mayor F1-Score de la clase
defectuosa (desempate por Recall y PR-AUC): **Regresión Logística + SMOTENC**.

| Accuracy | Precision | Recall | F1     | ROC-AUC | PR-AUC |
|----------|-----------|--------|--------|---------|--------|
| 0.7075   | 0.2626    | 0.7109 | 0.3836 | 0.7726  | 0.3635 |

El dataset está desbalanceado (12.81% de defectuosos), por eso la Accuracy no
basta: se prioriza detectar defectos (Recall) controlando las falsas alarmas.
El umbral de decisión es 0.50 y se guarda junto al modelo.

## Docker

```powershell
docker build -t defectos-mlops:1.0 .
docker run --rm -p 8000:8000 defectos-mlops:1.0
```

## Despliegue en Render

El archivo `render.yaml` describe un servicio web que se construye desde el
`Dockerfile`. En Render: **New → Blueprint**, se elige este repositorio y cada
`push` a `main` vuelve a desplegar.

## Monitoreo y reentrenamiento

`python -m src.monitor` compara los datos de entrenamiento con el lote de
inferencia (y con las predicciones registradas por la API) usando PSI:

- menor que 0.10: estable
- 0.10 a 0.25: revisar
- mayor que 0.25: drift significativo, se recomienda reentrenar

El caso es educativo: un sistema real exige además auditoría, seguridad y
revisión humana de las decisiones.
