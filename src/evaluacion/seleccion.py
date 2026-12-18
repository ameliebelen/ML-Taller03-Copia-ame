"""Decisiones tomadas solo con validación cruzada y tiempo, antes de abrir TEST."""

from __future__ import annotations

from typing import Any

from src.config import ENSAMBLES, REPRESENTACIONES, TOLERANCIA_F1
from src.modelos import Clave

CRITERIO = {
    "ensamble": (
        "Por representación gana el ensamble con mayor macro-F1 CV entre sus búsquedas. "
        "Ante un empate exacto decide la menor desviación entre folds y luego el orden RF, ADA, GB."
    ),
    "estrategia": (
        f"Se recomienda RandomizedSearchCV si su macro-F1 CV queda a lo más {TOLERANCIA_F1} por "
        "debajo de GridSearchCV y además tarda menos; en otro caso, GridSearchCV. El margen es "
        "un criterio práctico, no una prueba estadística: se acepta ceder hasta un punto de "
        "macro-F1 a cambio de hacer la mitad de los ajustes de validación."
    ),
    "modelo_web": (
        "La interfaz parte con el ensamble ganador de la representación de mayor macro-F1 CV "
        "y la estrategia recomendada para ese par."
    ),
}


def recomendar_estrategia(grid: dict[str, Any], azar: dict[str, Any]) -> dict[str, Any]:
    """Compara las dos búsquedas de un mismo par representación × ensamble."""
    perdida = grid["f1_cv"] - azar["f1_cv"]
    ahorro = grid["tiempo_busqueda_s"] - azar["tiempo_busqueda_s"]
    return {
        "estrategia": "Random" if perdida <= TOLERANCIA_F1 and ahorro > 0 else "Grid",
        "perdida_f1_cv_random": perdida,
        "ahorro_random_s": ahorro,
    }


def seleccionar(base: str, registros: dict[Clave, dict[str, Any]]) -> dict[str, Any]:
    """Ensamble ganador y estrategia recomendada por representación."""
    pares: dict[str, dict[str, Any]] = {}
    ganadores: dict[str, dict[str, Any]] = {}
    for representacion in REPRESENTACIONES:
        opciones = []
        for orden, ensamble in enumerate(ENSAMBLES):
            grid = registros[Clave(base, representacion, ensamble, "Grid")]
            azar = registros[Clave(base, representacion, ensamble, "Random")]
            recomendacion = recomendar_estrategia(grid, azar)
            pares[f"{representacion}_{ensamble}"] = recomendacion
            mejor = max(grid, azar, key=lambda r: r["f1_cv"])  # si empatan, Grid
            opciones.append((-mejor["f1_cv"], mejor["de_cv"], orden, ensamble, recomendacion))
        f1, de, _, ensamble, recomendacion = min(opciones, key=lambda o: o[:3])
        ganadores[representacion] = {
            "ensamble": ensamble,
            "f1_cv": -f1,
            "de_cv": de,
            **recomendacion,
        }
    destacada = max(REPRESENTACIONES, key=lambda r: ganadores[r]["f1_cv"])
    web = Clave(
        base, destacada, ganadores[destacada]["ensamble"], ganadores[destacada]["estrategia"]
    )
    return {
        "base": base,
        "criterio": CRITERIO,
        "tolerancia_f1": TOLERANCIA_F1,
        "ganador_por_representacion": ganadores,
        "estrategia_por_par": pares,
        "modelo_web": web.como_dict(),
    }
