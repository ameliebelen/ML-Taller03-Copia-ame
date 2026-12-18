"""Las huellas detectan cualquier cambio real y nada más."""

from __future__ import annotations

import shutil
from dataclasses import replace

import numpy as np
import pytest

import src.huellas
from src.config import RAIZ
from src.datos.division import dividir
from src.huellas import describir_contexto, diferencias, huella_datos


def _con_pixeles(conjunto, X):
    return replace(conjunto, X=X, images=X.reshape(conjunto.images.shape))


def test_detecta_fotos_cambiadas_aunque_n_y_c_coincidan(conjunto):
    original = huella_datos(conjunto)
    intercambiadas = conjunto.X.copy()
    intercambiadas[[0, 1]] = intercambiadas[[1, 0]]
    un_gris = conjunto.X.copy()
    un_gris[3, 5] += 1 / 765  # el menor cambio posible en LFW: un nivel en un canal
    for X in (intercambiadas, un_gris):
        assert diferencias(original, huella_datos(_con_pixeles(conjunto, X))) == ["X_sha256"]
    y = conjunto.y.copy()
    y[[0, int(np.flatnonzero(y != y[0])[0])]] = y[[int(np.flatnonzero(y != y[0])[0]), 0]]
    assert diferencias(original, huella_datos(replace(conjunto, y=y))) == ["y_sha256"]


def test_ignora_el_ultimo_bit(conjunto):
    grises = np.rint(conjunto.X * 765).astype(np.float32) / np.float32(765)
    vecinos = np.nextafter(grises, np.float32(2))
    assert not np.array_equal(grises, vecinos)
    assert huella_datos(_con_pixeles(conjunto, vecinos)) == huella_datos(
        _con_pixeles(conjunto, grises)
    )


def test_el_contexto_se_repite_y_distingue_folds(conjunto):
    particion = dividir(conjunto.y)
    contexto = describir_contexto(conjunto, particion)
    assert describir_contexto(conjunto, dividir(conjunto.y)) == contexto
    invertidos = replace(particion, folds=particion.folds[::-1])
    distinto = describir_contexto(conjunto, invertidos)
    assert diferencias(contexto, distinto) == ["particion.folds_sha256"]
    assert {"python", "scikit-learn", "numpy"} <= set(contexto["versiones"])


@pytest.mark.parametrize(
    "archivo",
    [
        "config.py",
        "modelos.py",
        "protocolo.py",
        "datos/division.py",
        "datos/lfw.py",
        "datos/olivetti.py",
    ],
)
def test_la_huella_de_codigo_cubre_lo_que_decide_el_resultado(monkeypatch, tmp_path, archivo):
    shutil.copytree(RAIZ / "src", tmp_path / "src")
    original = src.huellas.huella_codigo()
    monkeypatch.setattr(src.huellas, "RAIZ", tmp_path)
    assert src.huellas.huella_codigo() == original
    ruta = tmp_path / "src" / archivo
    ruta.write_bytes(ruta.read_bytes().replace(b"\n", b"\r\n"))  # otro fin de línea no importa
    assert src.huellas.huella_codigo() == original
    ruta.write_text(ruta.read_text(encoding="utf-8") + "X = 1\n", encoding="utf-8")
    assert src.huellas.huella_codigo() != original
