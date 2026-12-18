"""Carga de Olivetti Faces."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import fetch_olivetti_faces

from src.config import DIR_CACHE, SEMILLA
from src.datos.base import CargadorRostros, validar_conjunto
from src.modelos import ConjuntoRostros


class CargadorOlivetti(CargadorRostros):
    """400 fotografías, 40 identidades, 64×64 píxeles en escala de grises."""

    nombre = "olivetti"

    def cargar(self) -> ConjuntoRostros:
        rostros = fetch_olivetti_faces(
            shuffle=True,
            random_state=SEMILLA,
            data_home=str(DIR_CACHE),
            download_if_missing=True,
        )
        y = np.asarray(rostros.target, dtype=int)
        identidades = np.unique(y)
        conjunto = ConjuntoRostros(
            nombre=self.nombre,
            images=np.asarray(rostros.images),
            X=np.asarray(rostros.data),
            y=y,
            nombres_identidades=[f"Identidad {i}" for i in identidades],
            ids_originales=identidades,
            indices_fuente=np.arange(y.size),
        )
        validar_conjunto(conjunto)
        return conjunto
