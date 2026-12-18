"""Figuras comparativas de la corrida."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from src.config import BASES, ENSAMBLES, ESTRATEGIAS, ETIQUETAS, REPRESENTACIONES
from src.corrida import Corrida
from src.modelos import Clave

FIGURAS = (
    "calidad_por_ensamble.png",
    "grid_frente_a_random.png",
    *(f"confusion_{base}.png" for base in BASES),
)
COLORES = {
    "RF": "#257de0",
    "ADA": "#f47230",
    "GB": "#00b894",
    "Grid": "#257de0",
    "Random": "#f47230",
}
TINTA, TENUE, REJILLA = "#1f1f1f", "#6b6b6b", "#e4e4e4"
ESTILO = {
    "font.size": 10,
    "axes.edgecolor": REJILLA,
    "axes.labelcolor": TENUE,
    "axes.titlecolor": TINTA,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": REJILLA,
    "xtick.color": TENUE,
    "ytick.color": TENUE,
}


def crear_figuras(
    corrida: Corrida, resumen: pd.DataFrame, selecciones: dict[str, Any]
) -> list[Path]:
    with plt.rc_context(ESTILO):
        rutas = [_calidad(corrida, resumen), _estrategias(corrida, resumen)]
        rutas += [_confusion(corrida, base, selecciones[base]) for base in BASES]
    return rutas


def _guardar(corrida: Corrida, figura: plt.Figure, nombre: str) -> Path:
    ruta = corrida.ruta / "figuras" / nombre
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta, dpi=160, facecolor="white", metadata={"Software": None})
    plt.close(figura)
    return ruta


def _calidad(corrida: Corrida, resumen: pd.DataFrame) -> Path:
    """Macro-F1 CV con su desviación y macro-F1 TEST, por ensamble (GridSearchCV)."""
    figura, ejes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    grid = resumen[resumen["estrategia"] == "Grid"]
    centros = np.arange(len(REPRESENTACIONES))
    for eje, base in zip(ejes, BASES):
        datos = grid[grid["base"] == base].set_index(["ensamble", "representacion"])
        for k, ensamble in enumerate(ENSAMBLES):
            filas = datos.loc[ensamble].loc[list(REPRESENTACIONES)]
            x = centros + (k - 1) * 0.27
            eje.bar(
                x, filas["f1_cv"], width=0.24, color=COLORES[ensamble], label=ETIQUETAS[ensamble]
            )
            eje.errorbar(x, filas["f1_cv"], yerr=filas["de_cv"], fmt="none", ecolor=TINTA,
                         elinewidth=1, capsize=3, label="± DE entre folds" if k == 2 else None)  # fmt: skip
            eje.scatter(x, filas["f1_test"], marker="D", s=34, facecolor="white", edgecolor=TINTA,
                        zorder=3, label="Macro-F1 TEST" if k == 2 else None)  # fmt: skip
        eje.set_xticks(centros, REPRESENTACIONES)
        eje.set_title(ETIQUETAS[base])
        eje.set_ylim(0, 1)
        eje.grid(axis="y")
        eje.tick_params(length=0)
    ejes[0].set_ylabel("Macro-F1 (barras: CV)")
    marcas, nombres = ejes[0].get_legend_handles_labels()
    figura.legend(marcas, nombres, loc="outside lower center", ncols=5, frameon=False)
    return _guardar(corrida, figura, "calidad_por_ensamble.png")


def _estrategias(corrida: Corrida, resumen: pd.DataFrame) -> Path:
    """Tiempo y macro-F1 CV de Grid y Random en los 18 pares."""
    figura, ejes = plt.subplots(2, 2, figsize=(11, 7.4), sharey="row", layout="constrained")
    pares = [(r, e) for r in REPRESENTACIONES for e in ENSAMBLES]
    alturas = np.arange(len(pares))[::-1]
    paneles = (
        ("tiempo_busqueda_s", "Tiempo de búsqueda (s, escala log)"),
        ("f1_cv", "Macro-F1 CV"),
    )
    for fila, base in zip(ejes, BASES):
        datos = resumen[resumen["base"] == base].set_index(
            ["estrategia", "representacion", "ensamble"]
        )
        for eje, (columna, titulo) in zip(fila, paneles):
            valores = {e: datos.loc[e].loc[pares, columna].to_numpy() for e in ESTRATEGIAS}
            eje.hlines(alturas, valores["Grid"], valores["Random"], color="#b8b8b8", linewidth=2)
            for estrategia, tamano in (("Grid", 80), ("Random", 34)):
                eje.scatter(valores[estrategia], alturas, s=tamano, color=COLORES[estrategia],
                            edgecolor="white", linewidth=1, zorder=3, label=ETIQUETAS[estrategia])  # fmt: skip
            eje.set_title(f"{ETIQUETAS[base]} · {titulo}")
            eje.grid(axis="x")
            eje.tick_params(length=0)
        fila[0].set_xscale("log")
        fila[0].xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        fila[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        fila[0].xaxis.set_minor_formatter(NullFormatter())
        fila[1].set_xlim(0, 1)
        fila[0].set_yticks(alturas, [f"{r} · {ETIQUETAS[e]}" for r, e in pares])
    marcas, nombres = ejes[0, 0].get_legend_handles_labels()
    figura.legend(marcas, nombres, loc="outside lower center", ncols=2, frameon=False)
    return _guardar(corrida, figura, "grid_frente_a_random.png")


def _confusion(corrida: Corrida, base: str, seleccion: dict[str, Any]) -> Path:
    """Matriz de confusión del modelo elegido por CV; cada fila suma 1."""
    clave = Clave(**seleccion["modelo_web"])
    matriz = pd.read_csv(corrida.confusion(clave), index_col=0).to_numpy()
    figura, eje = plt.subplots(figsize=(7.4, 6.6), layout="constrained")
    imagen = eje.imshow(matriz / matriz.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    eje.set_title(
        f"{ETIQUETAS[base]} · {clave.representacion} + {ETIQUETAS[clave.ensamble]} "
        f"({clave.estrategia}) en TEST"
    )
    eje.set_xlabel("ID predicho")
    eje.set_ylabel("ID real")
    eje.tick_params(length=0)
    barra = figura.colorbar(imagen, ax=eje, shrink=0.8)
    barra.set_label("Fracción de las fotos de cada identidad")
    barra.outline.set_visible(False)
    return _guardar(corrida, figura, f"confusion_{base}.png")
