"""Comprobaciones sobre una corrida terminada, recalculadas desde sus archivos."""

from __future__ import annotations

import ast
from collections.abc import Callable
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.config import BASES, ESTRATEGIAS, N_FOLDS, N_ITER_RANDOM
from src.corrida import TABLAS_FINALES, Corrida, ErrorCorrida
from src.evaluacion.comparacion import construir_tablas
from src.evaluacion.figuras import FIGURAS
from src.evaluacion.metricas import medir, tabla_confusion, tabla_errores, tabla_predicciones
from src.evaluacion.seleccion import seleccionar
from src.experimento import (
    COLUMNAS_RESUMEN,
    armar_resumen,
    huella_registro,
    preparar_base,
    tablas_de_datos,
)
from src.huellas import diferencias, sha_archivo
from src.modelos import BasePreparada, Clave, claves_de
from src.protocolo import crear_ensambles, crear_espacios, crear_pipeline, crear_representaciones

# Los puntajes comunes salen de los mismos ajustes deterministas; el margen solo
# cubre el redondeo de promediar tres folds.
TOLERANCIA = 1e-12


def exigir(condicion: bool, mensaje: str) -> None:
    if not condicion:
        raise ErrorCorrida(mensaje)


def verificar(corrida: Corrida, avisar: Callable[[str], None] = print) -> bool:
    """Ejecuta todas las comprobaciones, informa cada una y dice si pasaron todas."""
    pruebas: list[tuple[str, Callable[[], str]]] = []
    preparadas: dict[str, BasePreparada] = {}
    for base in BASES:
        pruebas += [
            (f"{base}: datos, partición y folds", lambda b=base: _datos(corrida, b, preparadas)),
            (f"{base}: búsquedas y candidatos", lambda b=base: _busquedas(corrida, b)),
            (f"{base}: selección previa a TEST", lambda b=base: _seleccion(corrida, b)),
            (
                f"{base}: métricas desde predicciones",
                lambda b=base: _metricas(corrida, b, preparadas),
            ),
            (f"{base}: modelos recargados", lambda b=base: _modelos(corrida, b, preparadas)),
        ]
    pruebas.append(("resumen y comparaciones", lambda: _tablas(corrida)))
    fallas = 0
    for nombre, prueba in pruebas:
        try:
            avisar(f"[OK]    {nombre}: {prueba()}")
        except Exception as error:  # una comprobación caída no debe ocultar las demás
            fallas += 1
            avisar(f"[FALLA] {nombre}: {type(error).__name__}: {error}")
    avisar(f"{len(pruebas) - fallas} de {len(pruebas)} comprobaciones pasaron.")
    return fallas == 0


def _preparada(base: str, preparadas: dict[str, BasePreparada]) -> BasePreparada:
    if base not in preparadas:
        preparadas[base] = preparar_base(base)
    return preparadas[base]


def _datos(corrida: Corrida, base: str, preparadas: dict[str, BasePreparada]) -> str:
    preparada = _preparada(base, preparadas)
    contexto = corrida.contexto(base)
    for seccion in ("protocolo", "datos", "particion"):
        distintos = diferencias(contexto[seccion], preparada.contexto[seccion], seccion)
        exigir(not distintos, f"no coincide {', '.join(distintos)}")
    for nombre, tabla in tablas_de_datos(preparada).items():
        guardada = pd.read_csv(corrida.dir_base(base) / nombre)
        exigir(guardada.to_csv(index=False) == tabla.to_csv(index=False), f"{nombre} no coincide")
    particion = contexto["particion"]
    return (
        f"N={contexto['datos']['X_forma'][0]}, C={contexto['datos']['n_clases']}, "
        f"TRAIN {particion['n_train']}, TEST {particion['n_test']}, {N_FOLDS} folds"
    )


def _canonicos(candidatos: Any) -> list[str]:
    return [str(sorted(c.items(), key=lambda par: par[0])) for c in candidatos]


def _leer_cv(corrida: Corrida, clave: Clave) -> pd.DataFrame:
    tabla = pd.read_csv(corrida.cv(clave))
    tabla.index = _canonicos(ast.literal_eval(p) for p in tabla["params"])
    return tabla


def _busquedas(corrida: Corrida, base: str) -> str:
    huella = corrida.leer_json(corrida.manifiesto(base))["contexto_sha256"]
    registros = corrida.registros(base, huella)
    candidatos = ajustes = 0
    for clave, registro in registros.items():
        tabla = _leer_cv(corrida, clave)
        espacio = _canonicos(ParameterGrid(crear_espacios()[clave.ensamble]))
        esperados = len(espacio) if clave.estrategia == "Grid" else N_ITER_RANDOM
        exigir(len(tabla) == esperados == registro["n_candidatos"], f"{clave.nombre}: candidatos")
        exigir(tabla.index.is_unique, f"{clave.nombre}: candidatos repetidos")
        exigir(set(tabla.index) <= set(espacio), f"{clave.nombre}: candidato fuera del espacio")
        for metrica in ("f1_macro", "accuracy"):
            for parte in ("test", "train"):
                columnas = [f"split{k}_{parte}_{metrica}" for k in range(N_FOLDS)]
                valores = tabla[columnas].to_numpy()
                exigir(bool(((valores >= 0) & (valores <= 1)).all()), f"{clave.nombre}: puntajes")
                media = np.abs(valores.mean(axis=1) - tabla[f"mean_{parte}_{metrica}"]).max()
                de = np.abs(valores.std(axis=1) - tabla[f"std_{parte}_{metrica}"]).max()
                exigir(max(media, de) <= TOLERANCIA, f"{clave.nombre}: media o DE")
        mejor = int(tabla["mean_test_f1_macro"].to_numpy().argmax())
        ganador = tabla.iloc[mejor]
        exigir(
            mejor == registro["best_index"]
            and ganador["mean_test_f1_macro"] == registro["f1_cv"]
            and ganador["std_test_f1_macro"] == registro["de_cv"]
            and ast.literal_eval(ganador["params"])
            == ast.literal_eval(registro["mejores_parametros"]),
            f"{clave.nombre}: el registro no corresponde al mejor candidato",
        )
        medido = N_FOLDS * (tabla["mean_fit_time"] + tabla["mean_score_time"]).sum()
        exigir(
            registro["tiempo_busqueda_s"] >= medido + registro["tiempo_reajuste_s"],
            f"{clave.nombre}: el tiempo no cubre los ajustes CV y el reajuste",
        )
        candidatos += len(tabla)
        ajustes += len(tabla) * registro["n_folds"]
    for clave in registros:
        if clave.estrategia == "Grid":
            _comparar_par(corrida, clave)
    sesiones = len({r["sesion"] for r in registros.values()})
    return (
        f"{len(registros)} búsquedas, {candidatos} candidatos, {ajustes} ajustes CV, "
        f"medidos en {sesiones} {'sesión' if sesiones == 1 else 'sesiones'}"
    )


def _comparar_par(corrida: Corrida, clave: Clave) -> None:
    """Random debe ser un subconjunto de Grid, con los mismos puntajes."""
    grid, azar = (
        _leer_cv(corrida, Clave(clave.base, clave.representacion, clave.ensamble, e))
        for e in ESTRATEGIAS
    )
    exigir(set(azar.index) <= set(grid.index), f"{clave.nombre}: Random no está dentro de Grid")
    puntajes = [c for c in grid.columns if c.startswith(("split", "mean_test", "mean_train"))]
    desvio = np.abs(grid.loc[azar.index, puntajes].to_numpy() - azar[puntajes].to_numpy()).max()
    exigir(desvio <= TOLERANCIA, f"{clave.nombre}: puntajes comunes difieren en {desvio:.2e}")
    ventaja = grid["mean_test_f1_macro"].max() - azar["mean_test_f1_macro"].max()
    exigir(ventaja >= -TOLERANCIA, f"{clave.nombre}: Random supera a Grid en CV")


def _seleccion(corrida: Corrida, base: str) -> str:
    registros = {c: corrida.leer_registro(c) for c in claves_de(base)}
    guardada = corrida.leer_json(corrida.seleccion(base))
    esperada = seleccionar(base, registros)
    exigir({k: guardada.get(k) for k in esperada} == esperada, "la selección no se reproduce")
    huellas = {c.nombre: huella_registro(r) for c, r in registros.items()}
    exigir(guardada["busquedas"] == huellas, "la selección corresponde a otras búsquedas")
    evaluacion = corrida.leer_json(corrida.evaluacion(base))
    exigir(
        evaluacion["seleccion_sha256"] == sha_archivo(corrida.seleccion(base)),
        "la evaluación usó otra selección",
    )
    ultima = max(datetime.fromisoformat(r["terminada"]) for r in registros.values())
    congelada = datetime.fromisoformat(guardada["congelada"])
    evaluada = datetime.fromisoformat(evaluacion["evaluada"])
    exigir(ultima <= congelada <= evaluada, "TEST se abrió antes de congelar la selección")
    ganadores = guardada["ganador_por_representacion"]
    return ", ".join(f"{r}: {g['ensamble']} ({g['estrategia']})" for r, g in ganadores.items())


def _metricas(corrida: Corrida, base: str, preparadas: dict[str, BasePreparada]) -> str:
    preparada = _preparada(base, preparadas)
    conjunto, indices = preparada.conjunto, preparada.particion.indices_test
    evaluacion = corrida.leer_json(corrida.evaluacion(base))
    filas = {Clave(*(f[c] for c in COLUMNAS_RESUMEN[:4])): f for f in evaluacion["filas"]}
    exigir(list(filas) == claves_de(base), "claves de la evaluación")
    for clave, fila in filas.items():
        registro = corrida.leer_registro(clave)
        heredadas = [c for c in COLUMNAS_RESUMEN if c in registro]
        exigir(all(fila[c] == registro[c] for c in heredadas), f"{clave.nombre}: fila y registro")
        exigir(fila["tiempo_prediccion_s"] > 0 and fila["tiempo_busqueda_s"] > 0, "tiempos")
        guardadas = pd.read_csv(corrida.predicciones(clave))
        predichas = guardadas["id_predicho"].to_numpy()
        esperadas = tabla_predicciones(conjunto, indices, predichas)
        exigir(
            guardadas.to_csv(index=False) == esperadas.to_csv(index=False),
            f"{clave.nombre}: las predicciones no cubren TEST en orden",
        )
        metricas = medir(conjunto.y[indices], predichas, conjunto.n_clases)
        exigir(all(fila[k] == v for k, v in metricas.items()), f"{clave.nombre}: métricas")
        confusion = tabla_confusion(conjunto.y[indices], predichas, conjunto.n_clases)
        exigir(
            corrida.confusion(clave).read_text(encoding="utf-8")
            == confusion.to_csv(lineterminator="\n"),
            f"{clave.nombre}: matriz de confusión",
        )
        exigir(
            int(confusion.to_numpy().sum()) == indices.size, f"{clave.nombre}: suma de la matriz"
        )
        errores = tabla_errores(confusion, conjunto.nombres_identidades)
        exigir(
            corrida.errores(clave).read_text(encoding="utf-8")
            == errores.to_csv(index=False, lineterminator="\n"),
            f"{clave.nombre}: errores por identidad",
        )
        exigir(
            int(errores["errores"].sum()) == int((~guardadas["acierto"]).sum()),
            f"{clave.nombre}: total de errores",
        )
    return f"18 modelos sobre {indices.size} fotos"


def _modelos(corrida: Corrida, base: str, preparadas: dict[str, BasePreparada]) -> str:
    preparada = _preparada(base, preparadas)
    conjunto, indices = preparada.conjunto, preparada.particion.indices_test
    X_test, clases = conjunto.X[indices], np.arange(conjunto.n_clases)
    X_train, y_train, _ = preparada.train
    for clave in claves_de(base):
        registro = corrida.leer_registro(clave)
        modelo = corrida.cargar_modelo(clave)
        esperado = crear_pipeline(
            crear_representaciones(conjunto.n_clases)[clave.representacion],
            crear_ensambles()[clave.ensamble],
        ).set_params(**ast.literal_eval(registro["mejores_parametros"]))
        exigir(repr(modelo) == repr(esperado), f"{clave.nombre}: configuración del pipeline")
        exigir(np.array_equal(modelo.classes_, clases), f"{clave.nombre}: classes_")
        _exigir_ajuste_en_train(clave, modelo, X_train, y_train)
        guardadas = pd.read_csv(corrida.predicciones(clave))["id_predicho"].to_numpy()
        exigir(np.array_equal(modelo.predict(X_test), guardadas), f"{clave.nombre}: predicciones")
        probabilidades = modelo.predict_proba(X_test)
        exigir(
            probabilidades.shape == (indices.size, clases.size)
            and bool(np.isfinite(probabilidades).all())
            and probabilidades.min() >= 0
            and probabilidades.max() <= 1
            and np.abs(probabilidades.sum(axis=1) - 1).max() <= 1e-9,
            f"{clave.nombre}: probabilidades",
        )
    return "18 pipelines ajustados con TRAIN repiten sus predicciones; probabilidades válidas"


def _exigir_ajuste_en_train(
    clave: Clave, modelo: Any, X_train: np.ndarray, y_train: np.ndarray
) -> None:
    """La media, las clases y la raíz de los árboles deben salir de todo TRAIN y nada más."""
    embedding, ensamble = modelo.named_steps["embedding"], modelo.named_steps["clasificador"]
    if clave.representacion == "LDA":
        centros = np.array([X_train[y_train == c].mean(axis=0) for c in np.unique(y_train)])
        correcto = np.allclose(embedding.means_, centros, atol=1e-4)
        correcto &= np.allclose(embedding.priors_ * y_train.size, np.bincount(y_train), atol=1e-2)
    else:
        pca = embedding if clave.representacion == "PCA" else embedding.named_steps["pca"]
        correcto = pca.n_samples_ == y_train.size
        correcto &= np.allclose(pca.mean_, X_train.mean(axis=0), atol=1e-4)
    arbol = np.ravel(ensamble.estimators_)[0].tree_
    # El bootstrap de Random Forest repite fotos, pero los pesos suman el total de TRAIN.
    total = arbol.weighted_n_node_samples[0] if clave.ensamble == "RF" else arbol.n_node_samples[0]
    exigir(bool(correcto) and total == y_train.size, f"{clave.nombre}: no se ajustó con TRAIN")


def _tablas(corrida: Corrida) -> str:
    resumen, selecciones = armar_resumen(corrida)
    claves = [c for base in BASES for c in claves_de(base)]
    exigir(
        [Clave(*fila) for fila in resumen[COLUMNAS_RESUMEN[:4]].itertuples(index=False)] == claves,
        "el resumen no tiene las 36 claves",
    )
    tablas = {"resumen_busquedas.csv": resumen, **construir_tablas(resumen, selecciones)}
    for nombre, tabla in tablas.items():
        texto = (corrida.ruta / nombre).read_text(encoding="utf-8")
        exigir(texto == tabla.to_csv(index=False, lineterminator="\n"), f"{nombre} no se reproduce")
    _exigir_archivos(corrida)
    candidatos = int(resumen["n_candidatos"].sum())
    ajustes = candidatos * N_FOLDS
    return (
        f"{len(resumen)} búsquedas, {candidatos} candidatos, {ajustes} ajustes CV + "
        f"{len(resumen)} reajustes = {ajustes + len(resumen)}"
    )


def _exigir_archivos(corrida: Corrida) -> None:
    """La carpeta debe tener exactamente los archivos del protocolo."""
    esperados = {corrida.ruta / nombre for nombre in TABLAS_FINALES}
    esperados |= {corrida.ruta / "figuras" / nombre for nombre in FIGURAS}
    for base in BASES:
        carpeta = corrida.dir_base(base)
        esperados |= {corrida.manifiesto(base), corrida.seleccion(base), corrida.evaluacion(base)}
        esperados |= {carpeta / n for n in ("identidades.csv", "particion.csv", "folds.csv")}
        for clave in claves_de(base):
            esperados |= {corrida.registro(clave), corrida.cv(clave), corrida.modelo(clave)}
            esperados |= set(corrida.archivos_evaluacion(clave))
    presentes = {p for p in corrida.ruta.rglob("*") if p.is_file() and p.name != ".DS_Store"}
    distintos = sorted(p.relative_to(corrida.ruta).as_posix() for p in esperados ^ presentes)
    exigir(not distintos, f"archivos que faltan o sobran: {', '.join(distintos[:5])}")
