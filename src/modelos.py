"""Contratos de datos que comparten los módulos del laboratorio."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from src.config import ENSAMBLES, ESTRATEGIAS, REPRESENTACIONES


@dataclass(frozen=True)
class ConjuntoRostros:
    """Fotografías, píxeles aplanados e identidades, alineados fila por fila.

    ``ids_originales[k]`` es el ID que tenía en la fuente la identidad ``k`` y
    ``indices_fuente[i]`` la posición de la foto ``i`` en lo que entregó
    scikit-learn antes de filtrar.
    """

    nombre: str
    images: np.ndarray
    X: np.ndarray
    y: np.ndarray
    nombres_identidades: list[str]
    ids_originales: np.ndarray
    indices_fuente: np.ndarray

    @property
    def n_clases(self) -> int:
        return int(np.unique(self.y).size)


@dataclass(frozen=True)
class Particion:
    """Índices de fotografías en el orden que devuelve ``train_test_split``.

    ``folds`` contiene pares (subtrain, validación) relativos a TRAIN; la foto
    global de una posición ``p`` es ``indices_train[p]``.
    """

    indices_train: np.ndarray
    indices_test: np.ndarray
    folds: list[tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class BasePreparada:
    """Una base cargada y partida. ``train`` es lo único que ven las búsquedas."""

    conjunto: ConjuntoRostros
    particion: Particion
    contexto: dict[str, Any]
    huella: str

    @property
    def train(self) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        indices = self.particion.indices_train
        return self.conjunto.X[indices], self.conjunto.y[indices], self.particion.folds


@dataclass(frozen=True, order=True)
class Clave:
    """Identifica una búsqueda y todos sus archivos."""

    base: str
    representacion: str
    ensamble: str
    estrategia: str

    @property
    def nombre(self) -> str:
        return f"{self.base}_{self.representacion}_{self.ensamble}_{self.estrategia}"

    def como_dict(self) -> dict[str, str]:
        return {
            "base": self.base,
            "representacion": self.representacion,
            "ensamble": self.ensamble,
            "estrategia": self.estrategia,
        }


def claves_de(base: str) -> list[Clave]:
    """Las 18 búsquedas de una base, en orden de ejecución."""
    return [Clave(base, *resto) for resto in product(REPRESENTACIONES, ENSAMBLES, ESTRATEGIAS)]
