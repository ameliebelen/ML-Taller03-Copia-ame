"""Contrato común de los cargadores de rostros."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from src.modelos import ConjuntoRostros


class CargadorRostros(ABC):
    """Carga un conjunto público y lo deja en el contrato images / X / y.

    X conserva el tipo que entrega scikit-learn (float32), como en el enunciado.
    """

    @abstractmethod
    def cargar(self) -> ConjuntoRostros:
        """Devuelve fotografías, píxeles aplanados y la identidad de cada fila."""


def validar_conjunto(conjunto: ConjuntoRostros) -> None:
    """Comprueba que fotos, filas, etiquetas y nombres estén alineados."""
    if conjunto.images.ndim != 3:
        raise ValueError("images debe tener forma (N, H, W).")
    n, alto, ancho = conjunto.images.shape
    if conjunto.X.shape != (n, alto * ancho):
        raise ValueError(f"X debe tener forma {(n, alto * ancho)}; se recibió {conjunto.X.shape}.")
    if conjunto.y.shape != (n,):
        raise ValueError(f"y debe tener forma {(n,)}; se recibió {conjunto.y.shape}.")
    if conjunto.indices_fuente.shape != (n,):
        raise ValueError("indices_fuente debe tener un valor por fotografía.")
    if not np.isfinite(conjunto.X).all():
        raise ValueError("X contiene valores no finitos.")
    if not np.array_equal(conjunto.X, conjunto.images.reshape(n, -1)):
        raise ValueError("Las filas de X no corresponden a las fotografías de images.")
    if not np.array_equal(np.unique(conjunto.y), np.arange(conjunto.n_clases)):
        raise ValueError("Las etiquetas deben ser 0..C-1.")
    if not len(conjunto.nombres_identidades) == len(conjunto.ids_originales) == conjunto.n_clases:
        raise ValueError("Debe haber un nombre y un ID original por identidad.")
