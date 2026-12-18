"""Cargadores, selección de identidades y contrato de los conjuntos reales."""

from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np
import pytest
from sklearn.utils import Bunch

from src.config import DIR_CACHE
from src.datos import CARGADORES, cargar_base, validar_conjunto
from src.datos.lfw import CargadorLFW


def test_lfw_conserva_las_mas_frecuentes_y_reindexa():
    # Fotos por identidad: Ana 2, Beto 4, Caro 1, Dani 4, Eli 3.
    nombres = ["Ana", "Beto", "Caro", "Dani", "Eli"]
    y = np.array([0, 1, 1, 3, 4, 1, 3, 0, 4, 3, 2, 1, 4, 3])
    mascara, nuevo, elegidos, originales = CargadorLFW.seleccionar_identidades(y, nombres, 3)
    assert elegidos == ["Beto", "Dani", "Eli"]
    assert originales.tolist() == [1, 3, 4]
    assert mascara.sum() == 11
    # Cada foto sigue apuntando a la misma persona, en el mismo orden.
    assert [elegidos[i] for i in nuevo] == [nombres[i] for i in y[mascara]]
    assert np.array_equal(originales[nuevo], y[mascara])


def test_lfw_desempata_por_id_original():
    y = np.array([2, 2, 1, 1, 0, 0, 3, 3, 3])
    _, _, elegidos, originales = CargadorLFW.seleccionar_identidades(y, list("ABCD"), 3)
    assert elegidos == ["A", "B", "D"]
    assert originales.tolist() == [0, 1, 3]


@pytest.mark.parametrize(
    ("cambio", "mensaje"),
    [
        (lambda c: {"X": c.X[::-1]}, "no corresponden"),
        (lambda c: {"X": c.X[:, :-1]}, "X debe tener forma"),
        (lambda c: {"y": c.y[:-1]}, "y debe tener forma"),
        (lambda c: {"y": c.y + 1}, "0..C-1"),
        (lambda c: {"X": np.where(c.X == c.X.max(), np.nan, c.X)}, "no finitos"),
        (lambda c: {"nombres_identidades": c.nombres_identidades[:-1]}, "un nombre"),
        (lambda c: {"indices_fuente": c.indices_fuente[:-1]}, "indices_fuente"),
        (lambda c: {"images": c.X}, "images debe"),
    ],
)
def test_un_conjunto_desalineado_se_rechaza(conjunto, cambio, mensaje):
    validar_conjunto(conjunto)
    with pytest.raises(ValueError, match=mensaje):
        validar_conjunto(replace(conjunto, **cambio(conjunto)))


@pytest.mark.parametrize("base", ["olivetti", "lfw"])
def test_x_es_exactamente_lo_que_entrega_scikit_learn(base, monkeypatch):
    """Sin conversiones: el apéndice del enunciado usa ``faces.data`` tal cual."""
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 20)
    images = rng.random((60, 4, 3), dtype=np.float32)
    falso = Bunch(data=images.reshape(60, -1), images=images, target=y, target_names=list("ABC"))
    modulo = sys.modules[CARGADORES[base].__module__]
    monkeypatch.setattr(
        modulo,
        "fetch_olivetti_faces" if base == "olivetti" else "fetch_lfw_people",
        lambda **_: falso,
    )
    conjunto = cargar_base(base)
    assert conjunto.X.dtype == np.float32
    assert np.array_equal(conjunto.X, falso.data)


@pytest.mark.skipif(
    not (DIR_CACHE / "olivetti_py3.pkz").exists(), reason="ejecute antes: python main.py datos"
)
def test_olivetti_real():
    conjunto = cargar_base("olivetti")
    assert conjunto.images.shape == (400, 64, 64)
    assert np.bincount(conjunto.y).tolist() == [10] * 40


@pytest.mark.skipif(
    not (DIR_CACHE / "lfw_home" / "lfw_funneled").exists(),
    reason="ejecute antes: python main.py datos",
)
def test_lfw_real():
    conjunto = cargar_base("lfw")
    conteos = np.bincount(conjunto.y)
    assert conjunto.images.shape == (2773, 62, 47)
    assert conjunto.n_clases == len(set(conjunto.nombres_identidades)) == 50
    assert conteos.min() >= 20
    assert conjunto.nombres_identidades[int(conteos.argmax())] == "George W Bush"
    assert (np.diff(conjunto.ids_originales) > 0).all()
