"""Partición 75/25 y folds de validación cruzada, una sola vez por base."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import FRACCION_TEST, N_FOLDS, SEMILLA
from src.modelos import Particion


def dividir(y: np.ndarray) -> Particion:
    """Separa fotografías estratificando por identidad.

    Los índices conservan el orden de ``train_test_split``: ordenarlos
    cambiaría qué fotos recibe cada fold.
    """
    indices_train, indices_test = train_test_split(
        np.arange(y.size), test_size=FRACCION_TEST, stratify=y, random_state=SEMILLA
    )
    y_train = y[indices_train]
    separador = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEMILLA)
    folds = list(separador.split(np.zeros((y_train.size, 1)), y_train))
    particion = Particion(indices_train, indices_test, folds)
    validar_particion(particion, y)
    return particion


def validar_particion(particion: Particion, y: np.ndarray) -> None:
    """Exige conjuntos disjuntos, cobertura total y todas las clases en cada parte."""
    train, test = particion.indices_train, particion.indices_test
    if not np.array_equal(np.sort(np.concatenate([train, test])), np.arange(y.size)):
        raise ValueError("TRAIN y TEST deben ser disjuntos y cubrir todas las fotografías.")
    clases = np.unique(y)
    y_train = y[train]
    partes = {"TRAIN": y_train, "TEST": y[test]}
    if len(particion.folds) != N_FOLDS:
        raise ValueError(f"Se esperaban {N_FOLDS} folds y hay {len(particion.folds)}.")
    for k, (subtrain, validacion) in enumerate(particion.folds):
        juntas = np.sort(np.concatenate([subtrain, validacion]))
        if not np.array_equal(juntas, np.arange(train.size)):
            raise ValueError(f"El fold {k} no separa TRAIN en dos partes disjuntas.")
        partes[f"subtrain del fold {k}"] = y_train[subtrain]
        partes[f"validación del fold {k}"] = y_train[validacion]
    validadas = np.sort(np.concatenate([v for _, v in particion.folds]))
    if not np.array_equal(validadas, np.arange(train.size)):
        raise ValueError("Cada fila de TRAIN debe validar exactamente una vez.")
    for nombre, etiquetas in partes.items():
        if not np.array_equal(np.unique(etiquetas), clases):
            raise ValueError(f"Faltan identidades en {nombre}.")
