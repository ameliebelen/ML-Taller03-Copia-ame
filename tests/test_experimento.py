"""Protocolo completo en bases sintéticas: conteos, reserva de TEST y reanudación."""

from __future__ import annotations

import itertools
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_info

import main as cli
import src.experimento as modulo
import src.huellas
import src.protocolo
from src.config import RAIZ
from src.corrida import Corrida, ErrorCorrida, listar_corridas
from src.experimento import ErrorTestReservado, Experimento, preparar_base
from src.huellas import sha_archivo, sha_json
from src.modelos import Clave, claves_de
from src.protocolo import ejecutar_busqueda
from src.verificacion import verificar
from tests.conftest import crear_conjunto

BASES = ("olivetti", "lfw")


def callar(_: str) -> None:
    pass


def _interrumpir(*_, **__):
    raise KeyboardInterrupt


@pytest.fixture
def contador(monkeypatch):
    """Anota qué búsquedas se ejecutan de verdad."""
    hechas: list[Clave] = []
    original = modulo.ejecutar_busqueda

    def espia(clave, *resto):
        resultado = original(clave, *resto)
        hechas.append(clave)
        return resultado

    monkeypatch.setattr(modulo, "ejecutar_busqueda", espia)
    return hechas


def test_conteos_de_la_corrida(corrida):
    resumen = pd.read_csv(corrida.ruta / "resumen_busquedas.csv")
    assert len(resumen) == 36
    assert not resumen.duplicated(["base", "representacion", "ensamble", "estrategia"]).any()
    assert resumen["n_candidatos"].sum() == 324
    filas_cv = sum(len(pd.read_csv(corrida.cv(c))) for b in BASES for c in claves_de(b))
    assert filas_cv == 324 and filas_cv * 3 + 36 == 1008
    nombres = {p.name for p in (corrida.ruta / "figuras").iterdir()}
    assert nombres == {
        "calidad_por_ensamble.png", "grid_frente_a_random.png",
        "confusion_olivetti.png", "confusion_lfw.png",
    }  # fmt: skip


def test_la_verificacion_pasa_en_una_corrida_integra(corrida):
    avisos: list[str] = []
    assert verificar(corrida, avisos.append), "\n".join(avisos)
    assert "1008" in avisos[-2]


def _alterar_json(ruta, cambio):
    contenido = json.loads(ruta.read_text(encoding="utf-8"))
    cambio(contenido)
    ruta.write_text(json.dumps(contenido), encoding="utf-8")


def _alterar_csv(ruta, columna):
    """Cambia el primer valor de la columna por otro, siempre distinto."""
    tabla = pd.read_csv(ruta)
    valor = tabla.loc[0, columna]
    tabla.loc[0, columna] = valor - 1 if valor >= 1 else valor + 1
    tabla.to_csv(ruta, index=False)


CLAVE = Clave("lfw", "PCA", "RF", "Grid")


@pytest.mark.parametrize(
    ("alterar", "afectada"),
    [
        (lambda c: _alterar_csv(c.predicciones(CLAVE), "id_predicho"), "métricas"),
        (lambda c: _alterar_csv(c.cv(CLAVE), "split0_test_f1_macro"), "búsquedas"),
        (lambda c: _alterar_csv(c.errores(CLAVE), "errores"), "métricas"),
        (lambda c: _alterar_csv(c.dir_base("lfw") / "folds.csv", "posicion_train"), "partición"),
        (lambda c: _alterar_csv(c.ruta / "resumen_busquedas.csv", "f1_test"), "resumen"),
        (lambda c: _alterar_csv(c.ruta / "comparacion_estrategias.csv", "ahorro_s"), "resumen"),
        (lambda c: c.modelo(CLAVE).unlink(), "modelos"),
        (lambda c: (c.ruta / "figuras" / "confusion_lfw.png").unlink(), "resumen"),
        (lambda c: (c.dir_base("lfw") / "modelos" / "otro.joblib").write_bytes(b""), "resumen"),
        (lambda c: c.modelo(CLAVE).write_bytes(b"x"), "modelos"),
        (lambda c: _alterar_json(c.seleccion("lfw"), lambda s: s["modelo_web"].update(ensamble="?")), "selección"),
        (lambda c: _alterar_json(c.evaluacion("lfw"), lambda e: e.update(evaluada="2020-01-01T00:00:00-03:00")), "selección"),
    ],
)  # fmt: skip
def test_la_verificacion_detecta_alteraciones(corrida, alterar, afectada):
    alterar(corrida)
    avisos: list[str] = []
    assert not verificar(corrida, avisos.append)
    assert any(a.startswith("[FALLA]") and afectada in a for a in avisos)


def _falsificar(corrida, clave, **cambios):
    """Altera el registro y rehace selección y evaluación para que todo parezca coherente."""
    _alterar_json(corrida.registro(clave), lambda r: r.update(cambios))
    Experimento(corrida, callar).ejecutar()


@pytest.mark.parametrize("representacion", ["PCA", "LDA", "Fisherfaces"])
@pytest.mark.parametrize("ensamble", ["RF", "ADA", "GB"])
def test_la_verificacion_detecta_un_modelo_ajustado_con_test(corrida, representacion, ensamble):
    clave = Clave("olivetti", representacion, ensamble, "Grid")
    conjunto = preparar_base("olivetti").conjunto
    corrida.guardar_modelo(
        corrida.modelo(clave), clone(corrida.cargar_modelo(clave)).fit(conjunto.X, conjunto.y)
    )
    _falsificar(corrida, clave, modelo_sha256=sha_archivo(corrida.modelo(clave)))
    avisos: list[str] = []
    assert not verificar(corrida, avisos.append)
    assert any("no se ajustó con TRAIN" in a for a in avisos)


def test_la_verificacion_detecta_un_clasificador_ajustado_con_menos_fotos(corrida):
    clave = Clave("olivetti", "PCA", "GB", "Grid")
    X, y, _ = preparar_base("olivetti").train
    modelo = corrida.cargar_modelo(clave)
    modelo.named_steps["clasificador"].fit(
        modelo.named_steps["embedding"].transform(X)[:150], y[:150]
    )
    corrida.guardar_modelo(corrida.modelo(clave), modelo)
    _falsificar(corrida, clave, modelo_sha256=sha_archivo(corrida.modelo(clave)))
    avisos: list[str] = []
    assert not verificar(corrida, avisos.append)
    assert any("no se ajustó con TRAIN" in a for a in avisos)


def test_la_verificacion_exige_que_el_tiempo_incluya_el_reajuste(corrida):
    registro = corrida.leer_registro(CLAVE)
    sin_reajuste = registro["tiempo_busqueda_s"] - registro["tiempo_reajuste_s"]
    tabla = pd.read_csv(corrida.cv(CLAVE))
    medido = 3 * (tabla["mean_fit_time"] + tabla["mean_score_time"]).sum()
    _falsificar(corrida, CLAVE, tiempo_busqueda_s=min(sin_reajuste, medido))
    avisos: list[str] = []
    assert not verificar(corrida, avisos.append)
    assert any("no cubre" in a for a in avisos)


def test_los_tiempos_se_toman_alrededor_de_fit_y_predict(sintetico, monkeypatch):
    """Con un reloj que avanza 1 por lectura, cada tiempo debe ser exactamente 1."""
    for objeto in (modulo, src.protocolo):
        monkeypatch.setattr(objeto, "perf_counter", itertools.count().__next__)
    corrida = Corrida("reloj")
    Experimento(corrida, callar).ejecutar(["olivetti"])
    filas = corrida.leer_json(corrida.evaluacion("olivetti"))["filas"]
    assert {(f["tiempo_busqueda_s"], f["tiempo_prediccion_s"]) for f in filas} == {(1, 1)}


# --- reserva de TEST -------------------------------------------------------------------
def test_las_busquedas_no_tocan_test(corrida, sintetico):
    """Con las fotos de TEST borradas, las búsquedas entregan exactamente lo mismo."""
    preparada = preparar_base("olivetti")
    X = preparada.conjunto.X.copy()
    X[preparada.particion.indices_test] = np.nan
    ciega = replace(preparada, conjunto=replace(preparada.conjunto, X=X))
    otra = Corrida("ciega")
    Experimento(otra, callar).buscar("olivetti", ciega)
    puntajes = [f"split{k}_test_f1_macro" for k in range(3)]
    for clave in claves_de("olivetti"):
        a, b = pd.read_csv(otra.cv(clave)), pd.read_csv(corrida.cv(clave))
        assert a[["params", *puntajes]].equals(b[["params", *puntajes]])


def test_test_sigue_reservado_hasta_congelar(sintetico):
    corrida = Corrida("nueva")
    experimento = Experimento(corrida, callar)
    preparada = experimento.preparar("olivetti")
    with pytest.raises(ErrorTestReservado, match="falta congelar"):
        experimento.abrir_test("olivetti", preparada)
    with pytest.raises(ErrorCorrida, match="Falta"):  # no se puede congelar sin las 18
        experimento.congelar_seleccion("olivetti", preparada)
    with pytest.raises(ErrorTestReservado):
        experimento.evaluar("olivetti", preparada)


def test_test_se_bloquea_si_cambia_una_busqueda(corrida):
    experimento = Experimento(corrida, callar)
    preparada = experimento.preparar("olivetti")
    X_test, y_test = experimento.abrir_test("olivetti", preparada)
    assert X_test.shape[0] == y_test.size == 60
    clave = claves_de("olivetti")[0]
    _alterar_json(corrida.registro(clave), lambda r: r.update(tiempo_busqueda_s=0.0))
    with pytest.raises(ErrorTestReservado, match="cambiaron"):
        experimento.abrir_test("olivetti", preparada)


def test_ambas_bases_se_congelan_antes_de_evaluar(corrida):
    leer = lambda ruta, campo: datetime.fromisoformat(corrida.leer_json(ruta)[campo])  # noqa: E731
    congeladas = [leer(corrida.seleccion(b), "congelada") for b in BASES]
    evaluadas = [leer(corrida.evaluacion(b), "evaluada") for b in BASES]
    terminadas = [leer(corrida.registro(c), "terminada") for b in BASES for c in claves_de(b)]
    assert max(terminadas) <= min(congeladas) <= max(congeladas) <= min(evaluadas)


# --- reanudación ------------------------------------------------------------------------
def test_interrumpir_y_retomar_no_duplica(sintetico, monkeypatch, contador):
    corrida = Corrida("cortada")
    contada = modulo.ejecutar_busqueda

    def cortar(clave, *resto):
        if len(contador) == 3:
            raise KeyboardInterrupt
        return contada(clave, *resto)

    monkeypatch.setattr(modulo, "ejecutar_busqueda", cortar)
    with pytest.raises(KeyboardInterrupt):
        Experimento(corrida, callar).ejecutar(["olivetti"])
    assert not corrida.seleccion("olivetti").exists()
    previas = {c: corrida.registro(c).read_bytes() for c in contador}
    monkeypatch.setattr(modulo, "ejecutar_busqueda", contada)
    Experimento(corrida, callar).ejecutar(["olivetti"])
    assert contador == claves_de("olivetti")
    assert all(corrida.registro(c).read_bytes() == antes for c, antes in previas.items())
    assert not (corrida.ruta / "resumen_busquedas.csv").exists()  # falta LFW
    Experimento(corrida, callar).ejecutar(["lfw"])
    assert contador == [*claves_de("olivetti"), *claves_de("lfw")]
    assert len(pd.read_csv(corrida.ruta / "resumen_busquedas.csv")) == 36
    assert verificar(corrida, callar)


def test_una_corrida_terminada_no_se_repite(corrida, contador):
    antes = {p: p.read_bytes() for p in corrida.ruta.rglob("*") if p.is_file()}
    Experimento(corrida, callar).ejecutar()
    assert contador == []
    assert {p: p.read_bytes() for p in corrida.ruta.rglob("*") if p.is_file()} == antes


@pytest.mark.parametrize("archivo", ["modelo", "cv", "registro"])
def test_un_archivo_danado_repite_solo_su_busqueda(corrida, contador, archivo):
    getattr(corrida, archivo)(CLAVE).write_text("{", encoding="utf-8")
    Experimento(corrida, callar).ejecutar()
    assert contador == [CLAVE]
    assert verificar(corrida, callar)


def test_un_registro_de_otro_contexto_no_se_reutiliza(corrida, contador):
    _alterar_json(corrida.registro(CLAVE), lambda r: r.update(contexto_sha256="otro"))
    Experimento(corrida, callar).ejecutar()
    assert contador == [CLAVE]


def test_repetir_una_busqueda_invalida_lo_que_dependia_de_ella(corrida, monkeypatch):
    corrida.modelo(CLAVE).unlink()
    monkeypatch.setattr(Experimento, "congelar_seleccion", _interrumpir)
    with pytest.raises(KeyboardInterrupt):
        Experimento(corrida, callar).ejecutar()
    assert not corrida.seleccion("lfw").exists() and not corrida.evaluacion("lfw").exists()
    assert not (corrida.ruta / "resumen_busquedas.csv").exists()
    assert not (corrida.ruta / "figuras").exists()


def test_un_corte_al_guardar_deja_la_busqueda_pendiente(corrida, monkeypatch, contador):
    _alterar_json(corrida.registro(CLAVE), lambda r: r.update(contexto_sha256="otro"))
    with monkeypatch.context() as parche:
        parche.setattr(Corrida, "guardar_modelo", _interrumpir)
        with pytest.raises(KeyboardInterrupt):
            Experimento(corrida, callar).ejecutar()
    assert not corrida.registro(CLAVE).exists()
    Experimento(corrida, callar).ejecutar()
    assert contador == [CLAVE, CLAVE] and verificar(corrida, callar)


def test_dos_ejecuciones_no_comparten_corrida(corrida):
    """Otro proceso queda fuera mientras la corrida está en uso y entra cuando se libera."""
    codigo = (
        "import sys; from pathlib import Path; from src.corrida import Corrida\n"
        "with Corrida('oficial', Path(sys.argv[1])).en_uso(): print('entró')"
    )
    orden = [sys.executable, "-c", codigo, str(corrida.ruta.parent)]
    with corrida.en_uso():
        dentro = subprocess.run(orden, cwd=RAIZ, capture_output=True, text=True, check=False)
        with pytest.raises(ErrorCorrida, match="Otra ejecución"):
            Experimento(Corrida("oficial"), callar).ejecutar()
    despues = subprocess.run(orden, cwd=RAIZ, capture_output=True, text=True, check=False)
    assert dentro.returncode != 0 and "Otra ejecución" in dentro.stderr
    assert despues.stdout.strip() == "entró"


def test_una_corrida_no_se_confunde_por_mayusculas(corrida):
    with pytest.raises(ErrorCorrida, match="Ya existe la corrida 'oficial'"):
        Corrida("Oficial")
    shutil.copytree(corrida.ruta, corrida.ruta.parent / "oficial copia")
    assert listar_corridas() == ["oficial"]


def test_una_evaluacion_danada_se_rehace_sin_buscar(corrida, contador):
    corrida.predicciones(CLAVE).unlink()
    Experimento(corrida, callar).ejecutar()
    assert contador == []
    assert verificar(corrida, callar)


def _fotos_movidas(base):
    conjunto = crear_conjunto(base)
    orden = np.r_[1, 0, 2 : conjunto.y.size]
    return replace(
        conjunto, X=conjunto.X[orden], images=conjunto.images[orden], y=conjunto.y[orden]
    )


@pytest.mark.parametrize(
    ("objeto", "atributo", "valor", "campo"),
    [
        (modulo, "cargar_base", _fotos_movidas, "datos.X_sha256"),
        (src.huellas, "versiones", lambda: {"scikit-learn": "0"}, "versiones.scikit-learn"),
        (src.huellas, "huella_codigo", lambda: "otro", "codigo_sha256"),
        (src.huellas, "equipo", lambda: {"procesador": "otro"}, "equipo.procesador"),
        (src.huellas, "describir_protocolo", lambda n: {"semilla": 7}, "protocolo.semilla"),
    ],
)
def test_otro_contexto_no_se_mezcla(corrida, monkeypatch, contador, objeto, atributo, valor, campo):
    antes = corrida.manifiesto("olivetti").read_bytes()
    monkeypatch.setattr(objeto, atributo, valor)
    with pytest.raises(ErrorCorrida, match="otro contexto") as error:
        Experimento(corrida, callar).ejecutar(["olivetti"])
    assert campo in str(error.value) and "--rehacer" in str(error.value)
    assert contador == [] and corrida.manifiesto("olivetti").read_bytes() == antes


def test_las_busquedas_corren_con_un_hilo_de_blas(corrida, monkeypatch):
    hilos = []
    original = GridSearchCV.fit

    def espia(self, *args, **kwargs):
        hilos.extend(d["num_threads"] for d in threadpool_info() if d["user_api"] == "blas")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(GridSearchCV, "fit", espia)
    X, y, folds = preparar_base("olivetti").train
    ejecutar_busqueda(claves_de("olivetti")[0], X, y, folds)
    assert hilos and set(hilos) == {1}


def test_rehacer_reemplaza_solo_la_base_pedida(corrida, monkeypatch, contador):
    lfw = {p: p.read_bytes() for p in corrida.dir_base("lfw").rglob("*") if p.is_file()}
    monkeypatch.setattr(
        modulo, "cargar_base", lambda b: _fotos_movidas(b) if b == "olivetti" else crear_conjunto(b)
    )
    Experimento(corrida, callar).ejecutar(["olivetti"], rehacer=True)
    assert contador == claves_de("olivetti")
    assert {p: p.read_bytes() for p in corrida.dir_base("lfw").rglob("*") if p.is_file()} == lfw
    assert verificar(corrida, callar)


def test_manifiesto_alterado(corrida):
    _alterar_json(corrida.manifiesto("lfw"), lambda m: m["contexto"]["datos"].update(n_clases=9))
    with pytest.raises(ErrorCorrida, match="alterado"):
        Experimento(corrida, callar).ejecutar(["lfw"])


def test_carpeta_sin_manifiesto_parte_de_cero(corrida, contador):
    corrida.manifiesto("lfw").unlink()
    Experimento(corrida, callar).ejecutar()
    assert contador == claves_de("lfw")
    assert verificar(corrida, callar)


# --- línea de comandos ---------------------------------------------------------------------
def test_cli(corrida, contador, capsys, monkeypatch):
    assert cli.main(["experimentos", "--corrida", "oficial"]) == 0
    assert contador == []
    assert cli.main(["verificar"]) == 0
    monkeypatch.setattr(cli, "preparar_base", preparar_base)
    assert cli.main(["datos"]) == 0
    assert "TRAIN 180  TEST 60" in capsys.readouterr().out
    corrida.modelo(CLAVE).unlink()
    assert cli.main(["verificar"]) == 1


def test_cli_informa_errores(corrida, capsys):
    assert cli.main(["olivetti", "--corrida", "../fuera"]) == 2
    assert cli.main(["verificar", "--corrida", "no_existe"]) == 2
    _alterar_json(corrida.manifiesto("lfw"), lambda m: m.update(contexto_sha256="x"))
    assert cli.main(["lfw", "--corrida", "oficial"]) == 2
    errores = capsys.readouterr().err
    assert "letras, números" in errores and "no_existe" in errores and "--rehacer" in errores
    with pytest.raises(SystemExit):
        cli.main(["robustez"])


def test_cli_interrumpida(sintetico, monkeypatch, capsys):
    monkeypatch.setattr(modulo, "ejecutar_busqueda", _interrumpir)
    assert cli.main(["olivetti"]) == 130
    assert "Interrumpido" in capsys.readouterr().err


def test_cli_una_sola_base_y_rehacer(sintetico, contador, capsys):
    assert cli.main(["olivetti"]) == 0
    assert "Falta lfw" in capsys.readouterr().out
    assert listar_corridas() == ["local"]
    assert cli.main(["olivetti", "--rehacer"]) == 0
    assert contador == claves_de("olivetti") * 2
    assert cli.main(["verificar", "--corrida", "local"]) == 2
    assert "no tiene lfw" in capsys.readouterr().err


def test_el_contexto_guardado_es_el_de_las_busquedas(corrida):
    for base in BASES:
        huella = sha_json(corrida.contexto(base))
        assert huella == preparar_base(base).huella
        assert all(r["contexto_sha256"] == huella for r in corrida.registros(base, huella).values())
