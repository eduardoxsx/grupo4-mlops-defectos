import numpy as np

from src.monitor import interpretar_psi, psi_numerico


def test_psi_misma_distribucion_es_estable():

    rng = np.random.default_rng(42)
    referencia = rng.normal(70, 8, 5000)
    actual = rng.normal(70, 8, 5000)

    assert psi_numerico(referencia, actual) < 0.10


def test_psi_detecta_drift():

    rng = np.random.default_rng(42)
    referencia = rng.normal(70, 8, 5000)
    actual = rng.normal(90, 8, 5000)

    assert psi_numerico(referencia, actual) > 0.25


def test_interpretacion_psi():

    assert interpretar_psi(0.05) == "estable"
    assert interpretar_psi(0.15) == "revisar"
    assert interpretar_psi(0.40) == "drift significativo"
