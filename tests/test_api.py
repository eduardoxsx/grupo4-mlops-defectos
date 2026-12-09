import pytest
from fastapi.testclient import TestClient

from src.api import app


REGISTRO = {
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


@pytest.fixture(scope="module")
def client():
    # El bloque with ejecuta el arranque de la API y carga el modelo.
    with TestClient(app) as test_client:
        yield test_client


def test_endpoint_principal(client):

    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_logo_disponible(client):

    response = client.get("/static/logo-uma.png")

    assert response.status_code == 200


def test_documentacion(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["estado"] == "Funcionando"


def test_model_info(client):

    response = client.get("/model-info")

    assert response.status_code == 200
    datos = response.json()
    assert datos["version_modelo"]
    assert "L1" in datos["categorias"]["linea_produccion"]


def test_predict(client):

    response = client.post("/predict", json=REGISTRO)

    assert response.status_code == 200
    datos = response.json()
    assert datos["prediccion"] in (0, 1)
    assert datos["clasificacion"] in ("Conforme", "Defectuoso")
    assert 0.0 <= datos["probabilidad_defecto"] <= 1.0
    assert datos["version_modelo"]


def test_predict_campo_faltante(client):

    datos = dict(REGISTRO)
    datos.pop("presion_bar")

    response = client.post("/predict", json=datos)

    assert response.status_code == 422


def test_predict_linea_invalida(client):

    datos = dict(REGISTRO)
    datos["linea_produccion"] = "L9"

    response = client.post("/predict", json=datos)

    assert response.status_code == 422


def test_predict_fuera_de_rango(client):

    datos = dict(REGISTRO)
    datos["humedad_pct"] = 250

    response = client.post("/predict", json=datos)

    assert response.status_code == 422


def test_predict_batch(client):

    response = client.post(
        "/predict/batch",
        json={"registros": [REGISTRO, REGISTRO]}
    )

    assert response.status_code == 200
    assert response.json()["total"] == 2
