"""Partición 75/25 y folds: orden, cobertura, estratificación y semilla fija."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import RAIZ
from src.datos.division import dividir, validar_particion


def test_conserva_el_orden_de_train_test_split(conjunto):
    y = conjunto.y
    train, test = train_test_split(np.arange(y.size), test_size=0.25, stratify=y, random_state=42)
    particion = dividir(y)
    assert np.array_equal(particion.indices_train, train)
    assert np.array_equal(particion.indices_test, test)
    # Ordenar los índices, como hacía el laboratorio anterior, entrega otros folds.
    separador = StratifiedKFold(3, shuffle=True, random_state=42)
    ordenados = np.sort(train)
    otros = [ordenados[v] for _, v in separador.split(ordenados.reshape(-1, 1), y[ordenados])]
    propios = [train[v] for _, v in particion.folds]
    assert any(set(a) != set(b) for a, b in zip(otros, propios))


def test_folds_del_enunciado(conjunto_desbalanceado):
    y = conjunto_desbalanceado.y
    particion = dividir(y)
    X_tr, y_tr = conjunto_desbalanceado.X[particion.indices_train], y[particion.indices_train]
    esperados = list(StratifiedKFold(3, shuffle=True, random_state=42).split(X_tr, y_tr))
    for (a, b), (c, d) in zip(particion.folds, esperados, strict=True):
        assert np.array_equal(a, c) and np.array_equal(b, d)


def test_estratifica_y_cubre_todo(conjunto):
    particion = dividir(conjunto.y)
    assert np.bincount(conjunto.y[particion.indices_test]).tolist() == [10] * 6
    y_train = conjunto.y[particion.indices_train]
    validadas = np.concatenate([v for _, v in particion.folds])
    assert np.array_equal(np.sort(validadas), np.arange(y_train.size))
    for _, validacion in particion.folds:
        assert np.bincount(y_train[validacion]).tolist() == [10] * 6


def test_una_particion_defectuosa_se_rechaza(conjunto):
    y, buena = conjunto.y, dividir(conjunto.y)
    subtrain, validacion = buena.folds[0]
    solapada = replace(buena, indices_test=np.r_[buena.indices_test, buena.indices_train[:1]])
    con_fuga = replace(
        buena, folds=[(np.r_[subtrain, validacion[:1]], validacion), *buena.folds[1:]]
    )
    repetida = replace(buena, folds=[buena.folds[0], buena.folds[0], buena.folds[1]])
    incompleta = replace(buena, folds=buena.folds[:2])
    for mala, mensaje in (
        (solapada, "disjuntos"),
        (con_fuga, "fold 0"),
        (repetida, "exactamente una vez"),
        (incompleta, "folds"),
    ):
        with pytest.raises(ValueError, match=mensaje):
            validar_particion(mala, y)


def test_el_entorno_no_cambia_la_semilla_ni_la_fraccion():
    entorno = {**os.environ, "RANDOM_STATE": "7", "TEST_SIZE": "0.5", "SEMILLA": "7"}
    codigo = "from src.config import SEMILLA, FRACCION_TEST; print(SEMILLA, FRACCION_TEST)"
    salida = subprocess.run(
        [sys.executable, "-c", codigo],
        cwd=RAIZ,
        env=entorno,
        capture_output=True,
        text=True,
        check=True,
    )
    assert salida.stdout.split() == ["42", "0.25"]
