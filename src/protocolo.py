"""Definición del experimento: representaciones, ensambles, espacios y búsquedas."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from src.config import (
    D_LDA_MAX,
    D_PCA,
    D_PCA_FISHERFACES,
    HILOS_BLAS,
    N_ITER_RANDOM,
    SEMILLA,
)
from src.modelos import Clave

Folds = list[tuple[np.ndarray, np.ndarray]]


def crear_representaciones(n_clases: int) -> dict[str, BaseEstimator]:
    """Transformaciones sin ajustar; ``n_clases`` se cuenta en TRAIN."""
    d = min(D_LDA_MAX, n_clases - 1)
    return {
        "PCA": PCA(n_components=D_PCA, svd_solver="full"),
        "LDA": LinearDiscriminantAnalysis(n_components=d, solver="svd"),
        "Fisherfaces": Pipeline(
            [
                ("pca", PCA(n_components=D_PCA_FISHERFACES, svd_solver="full")),
                ("lda", LinearDiscriminantAnalysis(n_components=d, solver="svd")),
            ]
        ),
    }


def crear_ensambles() -> dict[str, BaseEstimator]:
    """Ensambles sin ajustar, con los hiperparámetros que el enunciado deja fijos."""
    return {
        "RF": RandomForestClassifier(
            bootstrap=True, max_features="sqrt", n_jobs=1, random_state=SEMILLA
        ),
        "ADA": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(random_state=SEMILLA), random_state=SEMILLA
        ),
        "GB": GradientBoostingClassifier(loss="log_loss", subsample=1.0, random_state=SEMILLA),
    }


def crear_espacios() -> dict[str, dict[str, list]]:
    """Doce combinaciones por ensamble, las mismas para Grid y Random."""
    p = "clasificador__"
    return {
        "RF": {
            p + "n_estimators": [100, 200],
            p + "max_depth": [10, 20, None],
            p + "min_samples_leaf": [1, 2],
        },
        "ADA": {
            p + "n_estimators": [100, 200],
            p + "learning_rate": [0.05, 0.1, 1.0],
            p + "estimator__max_depth": [1, 2],
        },
        "GB": {
            p + "n_estimators": [50, 100],
            p + "learning_rate": [0.05, 0.1],
            p + "max_depth": [1, 2, 3],
        },
    }


def crear_pipeline(representacion: BaseEstimator, ensamble: BaseEstimator) -> Pipeline:
    """Une embedding y clasificador para que ambos se aprendan en cada fold."""
    return Pipeline([("embedding", clone(representacion)), ("clasificador", clone(ensamble))])


def crear_busqueda(
    pipeline: Pipeline, espacio: dict[str, list], estrategia: str, folds: Folds
) -> GridSearchCV | RandomizedSearchCV:
    """Búsqueda que recibe píxeles y reajusta una vez el mejor pipeline en TRAIN.

    Gana la mayor media de macro-F1. Ante un empate exacto scikit-learn toma el
    primer candidato evaluado: en Grid, el orden de ``ParameterGrid``; en
    Random, el orden del muestreo con semilla fija.
    """
    comun: dict[str, Any] = {
        "cv": folds,
        "scoring": {"f1_macro": "f1_macro", "accuracy": "accuracy"},
        "refit": "f1_macro",
        "n_jobs": 1,
        "return_train_score": True,
        "error_score": "raise",
    }
    if estrategia == "Grid":
        return GridSearchCV(clone(pipeline), espacio, **comun)
    if estrategia == "Random":
        return RandomizedSearchCV(
            clone(pipeline), espacio, n_iter=N_ITER_RANDOM, random_state=SEMILLA, **comun
        )
    raise ValueError(f"Estrategia desconocida: {estrategia}")


def ejecutar_busqueda(
    clave: Clave, X_train: np.ndarray, y_train: np.ndarray, folds: Folds
) -> tuple[GridSearchCV | RandomizedSearchCV, float]:
    """Corre una búsqueda completa, con su reajuste, y devuelve los segundos que tomó."""
    n_clases = int(np.unique(y_train).size)
    pipeline = crear_pipeline(
        crear_representaciones(n_clases)[clave.representacion], crear_ensambles()[clave.ensamble]
    )
    busqueda = crear_busqueda(pipeline, crear_espacios()[clave.ensamble], clave.estrategia, folds)
    with threadpool_limits(limits=HILOS_BLAS):
        inicio = perf_counter()
        busqueda.fit(X_train, y_train)
        segundos = perf_counter() - inicio
    return busqueda, segundos


def describir_protocolo(n_clases: int) -> dict[str, Any]:
    """Configuración efectiva en texto, para guardarla y detectar cambios."""

    def parametros(estimador: BaseEstimator) -> dict[str, str]:
        return {k: repr(v) for k, v in sorted(estimador.get_params(deep=True).items())}

    return {
        "representaciones": {k: parametros(v) for k, v in crear_representaciones(n_clases).items()},
        "ensambles": {k: parametros(v) for k, v in crear_ensambles().items()},
        "espacios": crear_espacios(),
        "semilla": SEMILLA,
        "n_iter_random": N_ITER_RANDOM,
        "hilos_blas": HILOS_BLAS,
    }
