"""Tablas comparativas construidas desde el resumen de las 36 búsquedas."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import BASES

PAR = ["base", "representacion", "ensamble"]


def comparar_estrategias(resumen: pd.DataFrame, selecciones: dict[str, Any]) -> pd.DataFrame:
    """Grid frente a Random en los 18 pares. Las diferencias son Grid menos Random."""
    valores = ["f1_cv", "f1_test", "tiempo_busqueda_s", "mejores_parametros"]
    ancha = resumen.pivot(index=PAR, columns="estrategia", values=valores)
    orden = pd.MultiIndex.from_frame(resumen[PAR].drop_duplicates())
    ancha = ancha.loc[orden]
    tabla = pd.DataFrame(index=ancha.index)
    for metrica in ("f1_cv", "f1_test"):
        for estrategia in ("Grid", "Random"):
            tabla[f"{metrica}_{estrategia.lower()}"] = ancha[(metrica, estrategia)].astype(float)
        tabla[f"dif_{metrica}"] = tabla[f"{metrica}_grid"] - tabla[f"{metrica}_random"]
    grid = ancha[("tiempo_busqueda_s", "Grid")].astype(float)
    azar = ancha[("tiempo_busqueda_s", "Random")].astype(float)
    tabla["tiempo_grid_s"], tabla["tiempo_random_s"] = grid, azar
    tabla["ahorro_s"] = grid - azar
    tabla["ahorro_pct"] = (100 * (grid - azar) / grid).where(grid > 0)
    parametros = ancha["mejores_parametros"]
    tabla["mismos_parametros"] = parametros["Grid"] == parametros["Random"]
    tabla = tabla.reset_index()
    tabla["recomendada_por_cv"] = [
        selecciones[f.base]["estrategia_por_par"][f"{f.representacion}_{f.ensamble}"]["estrategia"]
        for f in tabla.itertuples()
    ]
    return tabla


def comparar_ensambles(resumen: pd.DataFrame, selecciones: dict[str, Any]) -> pd.DataFrame:
    """Los tres ensambles en cada base y representación.

    Usa la búsqueda Grid, que recorre todo el espacio. El orden y el ganador
    salen de CV; las columnas ``*_test_observado`` son el resultado final.
    """
    tabla = resumen[resumen["estrategia"] == "Grid"].copy()
    grupo = tabla.groupby(["base", "representacion"], sort=False)
    tabla["puesto_cv"] = grupo["f1_cv"].rank(ascending=False, method="min").astype(int)
    tabla["puesto_test_observado"] = (
        grupo["f1_test"].rank(ascending=False, method="min").astype(int)
    )
    tabla["ganador_por_cv"] = [
        selecciones[f.base]["ganador_por_representacion"][f.representacion]["ensamble"]
        == f.ensamble
        for f in tabla.itertuples()
    ]
    tabla = tabla.rename(
        columns={"f1_test": "f1_test_observado", "accuracy_test": "accuracy_test_observado"}
    )
    columnas = [
        "f1_cv", "de_cv", "puesto_cv", "ganador_por_cv",
        "f1_test_observado", "accuracy_test_observado", "puesto_test_observado",
        "tiempo_busqueda_s", "tiempo_prediccion_s",
    ]  # fmt: skip
    return tabla[PAR + columnas].reset_index(drop=True)


def comparar_bases(resumen: pd.DataFrame) -> pd.DataFrame:
    """La misma configuración en Olivetti y LFW. La diferencia es Olivetti menos LFW."""
    fila = ["representacion", "ensamble", "estrategia"]
    metricas = ["f1_cv", "f1_test", "accuracy_test", "tiempo_busqueda_s"]
    ancha = resumen.pivot(index=fila, columns="base", values=metricas)
    ancha = ancha.loc[pd.MultiIndex.from_frame(resumen[fila].drop_duplicates())]
    tabla = pd.DataFrame(index=ancha.index)
    for metrica in metricas:
        for base in BASES:
            tabla[f"{metrica}_{base}"] = ancha[(metrica, base)]
    for metrica in ("f1_cv", "f1_test"):
        tabla[f"dif_{metrica}"] = tabla[f"{metrica}_olivetti"] - tabla[f"{metrica}_lfw"]
    return tabla.reset_index()


def construir_tablas(resumen: pd.DataFrame, selecciones: dict[str, Any]) -> dict[str, pd.DataFrame]:
    return {
        "comparacion_estrategias.csv": comparar_estrategias(resumen, selecciones),
        "comparacion_ensambles.csv": comparar_ensambles(resumen, selecciones),
        "comparacion_bases.csv": comparar_bases(resumen),
    }
