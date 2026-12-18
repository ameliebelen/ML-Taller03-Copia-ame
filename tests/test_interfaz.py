"""La web usa los pipelines guardados, explica qué falta y nunca entrena."""

from __future__ import annotations

import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

import src.experimento
import src.huellas
from src.config import RAIZ
from src.interfaz.servicio import ArtefactoNoDisponible, ServicioReconocimiento
from src.modelos import Clave, claves_de
from tests.conftest import crear_conjunto


@pytest.fixture(autouse=True)
def sin_entrenar(corrida, monkeypatch):
    """Después de preparar la corrida, cualquier intento de ajustar hace fallar la prueba."""

    def prohibido(*_, **__):
        raise AssertionError("la interfaz intentó entrenar")

    for clase in (
        Pipeline, PCA, LinearDiscriminantAnalysis, RandomForestClassifier,
        AdaBoostClassifier, GradientBoostingClassifier,
    ):  # fmt: skip
        monkeypatch.setattr(clase, "fit", prohibido)
    monkeypatch.setattr(src.experimento, "ejecutar_busqueda", prohibido)
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.mark.parametrize("base", ["olivetti", "lfw"])
def test_los_18_modelos_repiten_la_evaluacion(corrida, base):
    servicio = ServicioReconocimiento(corrida, base)
    for clave in claves_de(base):
        guardadas = pd.read_csv(corrida.predicciones(clave))
        for posicion in range(0, len(guardadas), 12):
            prediccion = servicio.predecir(posicion, clave)
            fila = guardadas.iloc[posicion]
            assert prediccion.id_predicho == fila["id_predicho"]
            assert prediccion.id_real == fila["id_real"]
            assert prediccion.acierto == fila["acierto"]
            assert prediccion.coincide_con_guardada
            tabla = prediccion.probabilidades
            assert tabla["id"].tolist() == list(range(servicio.conjunto.n_clases))
            assert tabla["identidad"].tolist() == servicio.conjunto.nombres_identidades
            fila_x = servicio.conjunto.X[[fila["indice_foto"]]]
            esperadas = corrida.cargar_modelo(clave).predict_proba(fila_x)[0]
            assert tabla.set_index("id")["probabilidad"].tolist() == pytest.approx(list(esperadas))
            elegida = tabla.set_index("id")["probabilidad"][prediccion.id_predicho]
            assert elegida == pytest.approx(tabla["probabilidad"].max())
            foto = servicio.conjunto.images[fila["indice_foto"]]
            assert np.array_equal(servicio.imagen(posicion), foto)


def test_fallos_del_servicio(corrida, monkeypatch):
    servicio = ServicioReconocimiento(corrida, "lfw")
    clave = claves_de("lfw")[0]
    with pytest.raises(IndexError):
        servicio.predecir(10_000, clave)
    with pytest.raises(ValueError, match="no pertenece"):
        servicio.predecir(0, claves_de("olivetti")[0])
    corrida.modelo(clave).write_bytes(b"x")
    with pytest.raises(ArtefactoNoDisponible, match="dañado") as error:
        servicio.predecir(0, clave)
    assert error.value.comando == "python main.py lfw --corrida local"
    corrida.predicciones(clave).unlink()
    with pytest.raises(ArtefactoNoDisponible, match="Falta"):
        servicio.predicciones_guardadas(clave)
    corrida.seleccion("lfw").unlink()
    with pytest.raises(ArtefactoNoDisponible, match="seleccion_cv"):
        servicio.modelo_inicial()


def test_rechaza_otros_datos_y_otra_version(corrida, monkeypatch):
    def fotos_movidas(base):
        conjunto = crear_conjunto(base)
        X = conjunto.X[::-1]
        return replace(conjunto, X=X, images=X.reshape(conjunto.images.shape))

    with monkeypatch.context() as parche:
        parche.setattr(src.experimento, "cargar_base", fotos_movidas)
        with pytest.raises(ArtefactoNoDisponible, match="X_sha256") as error:
            ServicioReconocimiento(corrida, "olivetti")
    assert error.value.comando == "python main.py olivetti --corrida local"
    otras = {**src.huellas.versiones(), "scikit-learn": "0.0"}
    monkeypatch.setattr(src.huellas, "versiones", lambda: otras)
    with pytest.raises(ArtefactoNoDisponible, match="versión de scikit-learn"):
        ServicioReconocimiento(corrida, "olivetti")


# --- la aplicación completa ------------------------------------------------------------
def abrir() -> AppTest:
    app = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=60).run()
    assert not app.exception
    return app


def control(app: AppTest, tipo: str, etiqueta: str):
    return next(c for c in getattr(app, tipo) if c.label == etiqueta)


def test_la_app_parte_con_el_modelo_elegido_por_cv(corrida):
    app = abrir()
    elegido = Clave(**corrida.leer_json(corrida.seleccion("olivetti"))["modelo_web"])
    assert control(app, "radio", "Representación").value == elegido.representacion
    assert control(app, "radio", "Ensamble").value == elegido.ensamble
    assert control(app, "radio", "Búsqueda").value == elegido.estrategia
    assert len(app.dataframe[0].value) == 6
    assert "60 fotografías" in app.caption[0].value


def test_la_app_muestra_aciertos_y_errores_en_ambas_bases(corrida):
    app = abrir()
    for base in ("olivetti", "lfw"):
        control(app, "radio", "Base").set_value(base).run()
        for estrategia in ("Grid", "Random"):
            control(app, "radio", "Búsqueda").set_value(estrategia).run()
            for filtro, caja in (("Aciertos", "success"), ("Errores", "error")):
                control(app, "radio", "Fotografías de TEST").set_value(filtro).run()
                assert not app.exception and len(getattr(app, caja)) == 1
                iguales = app.metric[0].value == app.metric[1].value
                assert iguales == (filtro == "Aciertos")
                assert not app.warning


def test_cambiar_de_base_reinicia_la_foto(corrida):
    app = abrir()
    control(app, "selectbox", "Fotografía").set_value(59).run()
    assert control(app, "selectbox", "Fotografía").value == 59
    control(app, "radio", "Base").set_value("lfw").run()
    assert not app.exception
    assert control(app, "selectbox", "Fotografía").value == 0
    assert len(app.dataframe[0].value) == 5


def test_cambiar_de_corrida_o_regenerarla_descarta_lo_anterior(corrida):
    shutil.copytree(corrida.ruta, corrida.ruta.parent / "local")
    app = abrir()
    assert control(app, "selectbox", "Corrida").options == ["local", "oficial"]
    assert control(app, "selectbox", "Corrida").value == "oficial"
    control(app, "selectbox", "Fotografía").set_value(7).run()
    control(app, "selectbox", "Corrida").set_value("local").run()
    assert control(app, "selectbox", "Fotografía").value == 0
    shutil.rmtree(corrida.ruta.parent / "local" / "olivetti")
    app.run()
    assert not app.exception and "Falta local/olivetti/manifiesto.json" in app.error[0].value


def test_la_app_explica_como_regenerar(corrida):
    elegido = Clave(**corrida.leer_json(corrida.seleccion("olivetti"))["modelo_web"])
    corrida.modelo(elegido).unlink()
    app = abrir()
    assert elegido.nombre in app.error[0].value
    assert app.code[0].value == "python main.py olivetti --corrida local"
    assert not app.metric
    # Los demás modelos siguen disponibles.
    control(app, "radio", "Base").set_value("lfw").run()
    assert not app.exception and app.metric


def test_una_carpeta_ajena_no_rompe_la_app(corrida):
    shutil.copytree(corrida.ruta, corrida.ruta.parent / "oficial copia")
    assert control(abrir(), "selectbox", "Corrida").options == ["oficial"]


def test_sin_corridas(corrida):
    shutil.rmtree(corrida.ruta)
    app = abrir()
    assert "No hay ninguna corrida" in app.error[0].value
    assert app.code[0].value == "python main.py experimentos --corrida local"
