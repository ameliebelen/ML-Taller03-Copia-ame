"""Configuración exacta del enunciado y ausencia de fuga dentro de la validación cruzada."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV
from sklearn.utils.validation import check_is_fitted

from src.datos.division import dividir
from src.protocolo import (
    crear_busqueda,
    crear_ensambles,
    crear_espacios,
    crear_pipeline,
    crear_representaciones,
)


def test_espacios_del_enunciado():
    p = "clasificador__"
    assert crear_espacios() == {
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
    assert [len(ParameterGrid(e)) for e in crear_espacios().values()] == [12, 12, 12]


def test_hiperparametros_fijos():
    rf, ada, gb = crear_ensambles().values()
    assert (rf.bootstrap, rf.max_features, rf.n_jobs, rf.random_state) == (True, "sqrt", 1, 42)
    assert (ada.random_state, ada.estimator.random_state) == (42, 42)
    assert type(ada.estimator).__name__ == "DecisionTreeClassifier"
    assert (gb.loss, gb.subsample, gb.random_state) == ("log_loss", 1.0, 42)


@pytest.mark.parametrize(("n_clases", "d"), [(40, 20), (50, 20), (21, 20), (20, 19), (6, 5)])
def test_representaciones_fijas(n_clases, d):
    pca, lda, fisher = crear_representaciones(n_clases).values()
    assert (pca.n_components, pca.svd_solver) == (20, "full")
    assert (lda.n_components, lda.solver) == (d, "svd")
    pasos = dict(fisher.steps)
    assert isinstance(pasos["pca"], PCA) and isinstance(pasos["lda"], LinearDiscriminantAnalysis)
    assert (pasos["pca"].n_components, pasos["pca"].svd_solver) == (100, "full")
    assert (pasos["lda"].n_components, pasos["lda"].solver) == (d, "svd")


def test_dimensiones_en_cada_fold(conjunto):
    particion = dividir(conjunto.y)
    X, y = conjunto.X[particion.indices_train], conjunto.y[particion.indices_train]
    for subtrain, validacion in particion.folds:
        for nombre, columnas in (("PCA", 20), ("LDA", 5), ("Fisherfaces", 5)):
            representacion = clone(crear_representaciones(6)[nombre])
            Z = representacion.fit(X[subtrain], y[subtrain]).transform(X[validacion])
            assert Z.shape == (validacion.size, columnas)


@pytest.mark.parametrize("estrategia", ["Grid", "Random"])
def test_configuracion_de_la_busqueda(conjunto, estrategia):
    folds = dividir(conjunto.y).folds
    pipeline = crear_pipeline(crear_representaciones(6)["PCA"], crear_ensambles()["RF"])
    busqueda = crear_busqueda(pipeline, crear_espacios()["RF"], estrategia, folds)
    assert busqueda.cv is folds
    assert busqueda.estimator is not pipeline
    assert busqueda.scoring == {"f1_macro": "f1_macro", "accuracy": "accuracy"}
    assert (busqueda.refit, busqueda.n_jobs, busqueda.error_score) == ("f1_macro", 1, "raise")
    assert busqueda.return_train_score is True
    if estrategia == "Grid":
        assert type(busqueda) is GridSearchCV
    else:
        assert type(busqueda) is RandomizedSearchCV
        assert (busqueda.n_iter, busqueda.random_state) == (6, 42)
    for paso in ("embedding", "clasificador"):
        with pytest.raises(Exception, match="not fitted"):
            check_is_fitted(busqueda.estimator.named_steps[paso])


def test_estrategia_desconocida():
    pipeline = crear_pipeline(PCA(2), crear_ensambles()["RF"])
    with pytest.raises(ValueError, match="desconocida"):
        crear_busqueda(pipeline, {}, "Otra", [])


# --- espías: la primera columna de X identifica cada fotografía ----------------------
BITACORA: list[tuple[str, tuple[int, ...]]] = []


def _anotar(evento: str, X: np.ndarray) -> None:
    BITACORA.append((evento, tuple(X[:, 0].astype(int))))


class EmbeddingEspia(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        _anotar("fit_embedding", X)
        self.ajustado_ = True
        return self

    def transform(self, X):
        return X


class ClasificadorEspia(ClassifierMixin, BaseEstimator):
    def __init__(self, a=0, b=0):
        self.a, self.b = a, b

    def fit(self, X, y):
        _anotar("fit_clasificador", X)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        _anotar("predict", X)
        return np.resize(self.classes_, len(X))


def _espiar(conjunto, estrategia):
    BITACORA.clear()
    particion = dividir(conjunto.y)
    y = conjunto.y[particion.indices_train]
    X = np.column_stack([np.arange(y.size), np.zeros(y.size)])
    espacio = {"clasificador__a": [1, 2, 3], "clasificador__b": [1, 2, 3, 4]}
    pipeline = crear_pipeline(EmbeddingEspia(), ClasificadorEspia())
    crear_busqueda(pipeline, espacio, estrategia, particion.folds).fit(X, y)
    return particion


@pytest.mark.parametrize(("estrategia", "candidatos"), [("Grid", 12), ("Random", 6)])
def test_cada_fit_recibe_solo_su_subtrain(conjunto, estrategia, candidatos):
    particion = _espiar(conjunto, estrategia)
    todo = tuple(range(particion.indices_train.size))
    esperados = [tuple(s) for _ in range(candidatos) for s, _ in particion.folds] + [todo]
    for evento in ("fit_embedding", "fit_clasificador"):
        assert [filas for nombre, filas in BITACORA if nombre == evento] == esperados
    validaciones = {tuple(v) for _, v in particion.folds}
    subtrains = {tuple(s) for s, _ in particion.folds}
    assert {filas for nombre, filas in BITACORA if nombre == "predict"} == validaciones | subtrains


def test_adaboost_multiclase_es_samme(conjunto):
    """El peso de cada árbol y el voto siguen la fórmula SAMME con C > 2."""
    X, y, n_clases = conjunto.X[:, :20], conjunto.y, 6
    ada = crear_ensambles()["ADA"]
    ada.set_params(n_estimators=10, learning_rate=0.1, estimator__max_depth=2).fit(X, y)
    error = ada.estimator_errors_
    esperados = 0.1 * (np.log((1 - error) / error) + np.log(n_clases - 1))
    assert np.allclose(ada.estimator_weights_, esperados)
    votos = np.zeros((y.size, n_clases))
    for arbol, peso in zip(ada.estimators_, ada.estimator_weights_, strict=True):
        votos[np.arange(y.size), arbol.predict(X)] += peso
    assert np.array_equal(ada.predict(X), votos.argmax(axis=1))
    assert np.array_equal(ada.predict_proba(X).argmax(axis=1), ada.predict(X))
