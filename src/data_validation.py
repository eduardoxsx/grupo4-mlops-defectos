"""Contrato de datos: valida registros individuales y datasets completos.

Uso desde la terminal (falla con código 1 si los datos no cumplen):

    python -m src.data_validation
"""

import math
import sys

from .config import (
    ALLOWED_CATEGORIES,
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    NUMERIC_RANGES,
    TARGET,
)


def validate_record(record):
    """Valida un registro (dict) y lo devuelve limpio. Lanza ValueError si falla."""
    required = CATEGORICAL_COLS + NUMERIC_COLS

    missing = [col for col in required if col not in record]
    extra = [col for col in record if col not in required]

    if missing or extra:
        raise ValueError(
            f"Datos incorrectos. Faltantes: {missing}; "
            f"Adicionales: {extra}"
        )

    clean = {}

    for col in CATEGORICAL_COLS:
        value = record[col]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{col} debe contener texto válido."
            )

        value = value.strip()
        permitidos = ALLOWED_CATEGORIES[col]

        if value not in permitidos:
            raise ValueError(
                f"{col}='{value}' no es válido. Valores permitidos: {permitidos}."
            )

        clean[col] = value

    for col in NUMERIC_COLS:
        value = record[col]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"{col} debe ser numérico."
            )

        if not math.isfinite(float(value)):
            raise ValueError(
                f"{col} debe ser un número finito."
            )

        minimo, maximo = NUMERIC_RANGES[col]

        if not minimo <= float(value) <= maximo:
            raise ValueError(
                f"{col}={value} está fuera del rango permitido "
                f"[{minimo}, {maximo}]."
            )

        clean[col] = float(value)

    return clean


def validate_dataframe(df, require_target=True):
    """Valida un DataFrame completo y devuelve la lista de errores encontrados."""
    errores = []

    requeridas = CATEGORICAL_COLS + NUMERIC_COLS
    if require_target:
        requeridas = requeridas + [TARGET]

    faltantes = [col for col in requeridas if col not in df.columns]
    if faltantes:
        # Sin las columnas no tiene sentido seguir con el resto de reglas.
        return [f"Columnas obligatorias faltantes: {faltantes}"]

    if len(df) == 0:
        return ["El dataset no contiene filas."]

    nulos = df[requeridas].isna().sum()
    for col, cantidad in nulos[nulos > 0].items():
        errores.append(f"{col}: {int(cantidad)} valores nulos.")

    for col in CATEGORICAL_COLS:
        permitidos = set(ALLOWED_CATEGORIES[col])
        invalidos = sorted(
            set(df[col].dropna().astype(str).unique()) - permitidos
        )
        if invalidos:
            errores.append(
                f"{col}: categorías no permitidas {invalidos}. "
                f"Permitidas: {sorted(permitidos)}."
            )

    for col in NUMERIC_COLS:
        serie = df[col].dropna()
        try:
            serie = serie.astype(float)
        except (TypeError, ValueError):
            errores.append(f"{col}: contiene valores no numéricos.")
            continue

        minimo, maximo = NUMERIC_RANGES[col]
        fuera = int(((serie < minimo) | (serie > maximo)).sum())
        if fuera:
            errores.append(
                f"{col}: {fuera} valores fuera del rango [{minimo}, {maximo}]."
            )

    if require_target:
        valores = set(df[TARGET].dropna().unique().tolist())
        if not valores <= {0, 1}:
            errores.append(
                f"{TARGET}: solo admite 0 o 1, se encontró {sorted(valores)}."
            )

    return errores


def validar_o_fallar(df, require_target=True, nombre="dataset"):
    """Fail fast: detiene el pipeline si el dataset no cumple el contrato."""
    errores = validate_dataframe(df, require_target=require_target)
    if errores:
        detalle = "\n".join(f"  - {error}" for error in errores)
        raise ValueError(
            f"El {nombre} no cumple el contrato de datos:\n{detalle}"
        )


def main() -> int:
    from .eda import cargar_datos

    print("Validando contrato de datos del dataset de entrenamiento...")
    try:
        df = cargar_datos()
    except Exception as exc:
        print(f"ERROR: no se pudo cargar el dataset: {exc}")
        return 1

    errores = validate_dataframe(df, require_target=True)
    if errores:
        print("CONTRATO INCUMPLIDO:")
        for error in errores:
            print(f"  - {error}")
        return 1

    print(
        f"OK: {len(df):,} filas y {df.shape[1]} columnas cumplen el contrato "
        "(columnas, nulos, rangos, categorías y objetivo binario)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
