"""Bases sintéticas y una corrida completa pequeña que comparten las pruebas.

La corrida usa el mismo código que la oficial: 36 búsquedas, 324 candidatos y
1.008 ajustes. Solo cambian las fotos y la cantidad de árboles por ensamble.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator

import numpy as np
import pytest

import src.corrida
import src.experimento
import src.protocolo
import src.verificacion
from src.corrida import Corrida
from src.experimento import Experimento
from src.modelos import ConjuntoRostros
from src.protocolo import crear_espacios

FOTOS = {"olivetti": [40] * 6, "lfw": [70, 50, 45, 40, 35]}


def crear_conjunto(base: str) -> ConjuntoRostros:
    """Rostros de 12×12: la media de cada identidad más ruido, en orden mezclado."""
    rng = np.random.default_rng(len(base))
    y = rng.permutation(np.repeat(np.arange(len(FOTOS[base])), FOTOS[base]))
    X = rng.normal(size=(len(FOTOS[base]), 144))[y] + 2.0 * rng.normal(size=(y.size, 144))
    X = ((X - X.min()) / (X.max() - X.min())).astype(np.float32)
    return ConjuntoRostros(
        nombre=base,
        images=X.reshape(-1, 12, 12),
        X=X,
        y=y,
        nombres_identidades=[f"Persona {i}" for i in range(len(FOTOS[base]))],
        ids_originales=np.arange(len(FOTOS[base])) * 2,
        indices_fuente=np.arange(y.size),
    )


def espacios_livianos() -> dict[str, dict[str, list]]:
    """Las mismas doce combinaciones por ensamble, con pocos árboles."""
    espacios = crear_espacios()
    for ensamble, arboles in (("RF", [4, 8]), ("ADA", [4, 8]), ("GB", [1, 2])):
        espacios[ensamble]["clasificador__n_estimators"] = arboles
    return espacios


@pytest.fixture
def conjunto() -> ConjuntoRostros:
    return crear_conjunto("olivetti")


@pytest.fixture
def conjunto_desbalanceado() -> ConjuntoRostros:
    return crear_conjunto("lfw")


@pytest.fixture(scope="session")
def _corrida_base(tmp_path_factory) -> Iterator[Corrida]:
    raiz = tmp_path_factory.mktemp("resultados")
    with pytest.MonkeyPatch.context() as parche:
        _parchar(parche)
        corrida = Corrida("oficial", raiz)
        Experimento(corrida, avisar=lambda _: None).ejecutar()
    yield corrida


def _parchar(parche: pytest.MonkeyPatch) -> None:
    parche.setattr(src.experimento, "cargar_base", crear_conjunto)
    parche.setattr(src.protocolo, "crear_espacios", espacios_livianos)
    parche.setattr(src.verificacion, "crear_espacios", espacios_livianos)


@pytest.fixture
def sintetico(monkeypatch, tmp_path):
    """Reemplaza datos y espacios; los resultados van a una carpeta temporal."""
    _parchar(monkeypatch)
    monkeypatch.setattr(src.corrida, "DIR_RESULTADOS", tmp_path)
    return tmp_path


@pytest.fixture
def corrida(_corrida_base, sintetico) -> Corrida:
    """Copia de la corrida terminada, que cada prueba puede alterar."""
    shutil.copytree(_corrida_base.ruta, sintetico / "oficial")
    return Corrida("oficial")
