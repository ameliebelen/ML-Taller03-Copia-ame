"""Métricas, criterio de selección y signo de las comparaciones, con valores a mano."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ENSAMBLES, REPRESENTACIONES
from src.evaluacion.comparacion import construir_tablas
from src.evaluacion.metricas import (
    medir,
    tabla_confusion,
    tabla_errores,
    tabla_predicciones,
)
from src.evaluacion.seleccion import recomendar_estrategia, seleccionar
from src.modelos import claves_de

REALES = np.array([0, 0, 0, 1, 1, 2])
PREDICHAS = np.array([0, 1, 1, 1, 1, 0])


def test_metricas_a_mano():
    # F1 por clase: 0 -> 2·1/(2+3) = 0,4; 1 -> 2·2/(4+2) = 2/3; 2 -> 0.
    medidas = medir(REALES, PREDICHAS, 3)
    assert medidas["f1_test"] == pytest.approx((0.4 + 2 / 3) / 3)
    assert medidas["accuracy_test"] == 0.5


def test_confusion_con_reales_en_filas():
    tabla = tabla_confusion(REALES, PREDICHAS, 3)
    assert tabla.to_numpy().tolist() == [[1, 2, 0], [0, 2, 0], [1, 0, 0]]
    errores = tabla_errores(tabla, ["a", "b", "c"])
    assert errores["soporte"].tolist() == [3, 2, 1]
    assert errores["errores"].tolist() == [2, 0, 1]
    assert errores["tasa_error"].tolist() == [2 / 3, 0, 1]
    assert errores["nombre"].tolist() == ["a", "b", "c"]
    assert errores["recibidas_de_otras"].tolist() == [1, 2, 0]
    assert errores["confundida_con"].tolist() == ["1:2", "", "0:1"]


def test_predicciones_con_nombres_y_aciertos(conjunto):
    indices = np.array([5, 2, 9])
    predichas = np.array([conjunto.y[5], (conjunto.y[2] + 1) % 6, conjunto.y[9]])
    tabla = tabla_predicciones(conjunto, indices, predichas)
    assert tabla["indice_foto"].tolist() == [5, 2, 9]
    assert tabla["acierto"].tolist() == [True, False, True]
    for columna in ("real", "predicho"):
        nombres = [f"Persona {i}" for i in tabla[f"id_{columna}"]]
        assert tabla[f"nombre_{columna}"].tolist() == nombres


@pytest.mark.parametrize(
    ("grid", "azar", "esperada"),
    [
        ((0.01, 100), (0.0, 50), "Random"),  # la pérdida es exactamente el margen
        ((0.80, 100), (0.80, 50), "Random"),
        ((0.80, 100), (0.795, 50), "Random"),
        ((0.80, 100), (0.78, 50), "Grid"),
        ((0.80, 100), (0.80, 120), "Grid"),
    ],
)
def test_criterio_de_costo(grid, azar, esperada):
    a, b = ({"f1_cv": f, "tiempo_busqueda_s": t} for f, t in (grid, azar))
    assert recomendar_estrategia(a, b)["estrategia"] == esperada


def _registros(base, f1=None, de=None):
    """18 registros iguales salvo los valores indicados por (representación, ensamble)."""
    return {
        c: {
            "f1_cv": (f1 or {}).get((c.representacion, c.ensamble), 0.5),
            "de_cv": (de or {}).get((c.representacion, c.ensamble), 0.1),
            "tiempo_busqueda_s": 10.0 if c.estrategia == "Grid" else 5.0,
        }
        for c in claves_de(base)
    }


def test_seleccion_y_desempates():
    f1 = {("LDA", "GB"): 0.9, ("PCA", "ADA"): 0.7}
    de = {("Fisherfaces", "GB"): 0.05}
    decision = seleccionar("olivetti", _registros("olivetti", f1, de))
    ganadores = {r: g["ensamble"] for r, g in decision["ganador_por_representacion"].items()}
    # Fisherfaces empata en F1 y gana GB por su menor desviación.
    assert ganadores == {"PCA": "ADA", "LDA": "GB", "Fisherfaces": "GB"}
    assert decision["modelo_web"] == {
        "base": "olivetti", "representacion": "LDA", "ensamble": "GB", "estrategia": "Random",
    }  # fmt: skip
    empate = seleccionar("lfw", _registros("lfw"))["ganador_por_representacion"]
    assert {g["ensamble"] for g in empate.values()} == {"RF"}


def test_comparaciones_grid_menos_random():
    filas = []
    for base in ("olivetti", "lfw"):
        for clave in claves_de(base):
            es_grid = clave.estrategia == "Grid"
            puesto = ENSAMBLES.index(clave.ensamble)
            filas.append(
                {
                    **clave.como_dict(),
                    "mejores_parametros": "{}",
                    "f1_cv": 0.6 - 0.1 * puesto - (0 if es_grid else 0.02),
                    "de_cv": 0.01,
                    "f1_test": 0.3 + 0.1 * puesto + (0 if es_grid else 0.05),
                    "accuracy_test": 0.5,
                    "tiempo_busqueda_s": 8.0 if es_grid else 6.0,
                    "tiempo_prediccion_s": 0.1,
                }
            )
    resumen = pd.DataFrame(filas)
    resumen.loc[0, "tiempo_busqueda_s"] = 0.0
    selecciones = {b: seleccionar(b, _registros(b)) for b in ("olivetti", "lfw")}
    tablas = construir_tablas(resumen, selecciones)
    pares = tablas["comparacion_estrategias.csv"]
    assert len(pares) == len(pares[["base", "representacion", "ensamble"]].drop_duplicates()) == 18
    assert np.allclose(pares["dif_f1_cv"], 0.02) and np.allclose(pares["dif_f1_test"], -0.05)
    assert pares["ahorro_s"].tolist()[1:] == [2.0] * 17
    assert np.isnan(pares["ahorro_pct"][0]) and np.allclose(pares["ahorro_pct"][1:], 25.0)
    ensambles = tablas["comparacion_ensambles.csv"]
    assert ensambles["puesto_cv"].tolist() == [1, 2, 3] * 6
    assert ensambles["puesto_test_observado"].tolist() == [3, 2, 1] * 6
    assert ensambles.loc[ensambles["ganador_por_cv"], "ensamble"].tolist() == ["RF"] * 6
    bases = tablas["comparacion_bases.csv"]
    assert len(bases) == 18 and set(bases["representacion"]) == set(REPRESENTACIONES)
    assert np.allclose(bases["dif_f1_cv"], 0)
