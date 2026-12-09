
import pytest

from src.data_validation import validate_record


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


def test_validacion_correcta():

    resultado = validate_record(REGISTRO)

    assert resultado["linea_produccion"] == "L1"


def test_columnas_faltantes():

    datos = dict(REGISTRO)
    datos.pop("presion_bar")

    with pytest.raises(ValueError):
        validate_record(datos)


def test_dato_no_numerico():

    datos = dict(REGISTRO)
    datos["temperatura_c"] = "caliente"

    with pytest.raises(ValueError):
        validate_record(datos)


def test_categoria_no_permitida():

    datos = dict(REGISTRO)
    datos["turno"] = "Madrugada"

    with pytest.raises(ValueError):
        validate_record(datos)


def test_valor_fuera_de_rango():

    datos = dict(REGISTRO)
    datos["humedad_pct"] = 150

    with pytest.raises(ValueError):
        validate_record(datos)


def test_dataframe_valido_e_invalido():

    import pandas as pd

    from src.data_validation import validate_dataframe

    fila = dict(REGISTRO, producto_defectuoso=0)

    assert validate_dataframe(pd.DataFrame([fila])) == []

    mala = dict(fila, linea_produccion="L9", temperatura_c=999)
    errores = validate_dataframe(pd.DataFrame([mala]))

    assert len(errores) == 2
