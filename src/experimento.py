"""Ejecución del laboratorio: buscar en TRAIN, congelar la selección y evaluar en TEST."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import BASES, HILOS_BLAS
from src.corrida import Corrida, ErrorCorrida, ahora
from src.datos import cargar_base
from src.datos.division import dividir
from src.evaluacion.comparacion import construir_tablas
from src.evaluacion.figuras import crear_figuras
from src.evaluacion.metricas import medir, tabla_confusion, tabla_errores, tabla_predicciones
from src.evaluacion.seleccion import seleccionar
from src.huellas import describir_contexto, diferencias, sha_archivo, sha_json
from src.modelos import BasePreparada, claves_de
from src.protocolo import ejecutar_busqueda

COLUMNAS_RESUMEN = [
    "base", "representacion", "ensamble", "estrategia",
    "mejores_parametros", "best_index", "n_candidatos",
    "f1_cv", "de_cv", "f1_test", "accuracy_test",
    "tiempo_busqueda_s", "tiempo_prediccion_s",
]  # fmt: skip


class ErrorTestReservado(ErrorCorrida):
    """Se pidió TEST antes de cerrar las búsquedas y congelar la selección."""


def avisar_en_consola(mensaje: str) -> None:
    """Escribe de inmediato, también cuando la salida va a un archivo."""
    print(mensaje, flush=True)


def preparar_base(base: str) -> BasePreparada:
    conjunto = cargar_base(base)
    particion = dividir(conjunto.y)
    contexto = describir_contexto(conjunto, particion)
    return BasePreparada(conjunto, particion, contexto, sha_json(contexto))


class Experimento:
    """Coordina las búsquedas, la selección y la evaluación de una corrida."""

    def __init__(self, corrida: Corrida, avisar: Callable[[str], None] = avisar_en_consola) -> None:
        self.corrida = corrida
        self.avisar = avisar
        self.sesion = ahora()  # distingue los tiempos medidos en ejecuciones distintas

    def ejecutar(self, bases: Iterable[str] = BASES, rehacer: bool = False) -> None:
        """Busca en todas las bases pedidas y solo después abre TEST."""
        bases = list(bases)
        with self.corrida.en_uso():
            preparadas = {base: self.preparar(base, rehacer) for base in bases}
            for base in bases:
                self.buscar(base, preparadas[base])
            for base in bases:
                self.congelar_seleccion(base, preparadas[base])
            for base in bases:
                self.evaluar(base, preparadas[base])
            self.consolidar()

    # --- preparación -------------------------------------------------------------
    def preparar(self, base: str, rehacer: bool = False) -> BasePreparada:
        """Carga la base y abre, o retoma, su carpeta en la corrida."""
        preparada = preparar_base(base)
        conjunto, particion = preparada.conjunto, preparada.particion
        n, alto, ancho = conjunto.images.shape
        self.avisar(
            f"== {base}: N={n}  C={conjunto.n_clases}  imagen {alto}x{ancho}  "
            f"TRAIN {particion.indices_train.size}  TEST {particion.indices_test.size}"
        )
        if rehacer:
            self.corrida.borrar_base(base)
        ruta = self.corrida.manifiesto(base)
        if ruta.exists():
            distintos = diferencias(self.corrida.contexto(base), preparada.contexto)
            if distintos:
                raise ErrorCorrida(
                    f"La corrida '{self.corrida.nombre}' de {base} se hizo con otro contexto "
                    f"({', '.join(distintos)}) y no se puede continuar ni mezclar. Use otro "
                    "nombre con --corrida NOMBRE o reemplácela con --rehacer."
                )
            return preparada
        if self.corrida.dir_base(base).exists():
            self.avisar(f"  {base}: había archivos sin manifiesto, no reutilizables; se descartan")
            self.corrida.borrar_base(base)
        self._guardar_datos(base, preparada)
        self.corrida.guardar_json(
            ruta,
            {
                "corrida": self.corrida.nombre,
                "base": base,
                "iniciada": ahora(),
                "contexto_sha256": preparada.huella,
                "contexto": preparada.contexto,
            },
        )
        return preparada

    def _guardar_datos(self, base: str, preparada: BasePreparada) -> None:
        carpeta = self.corrida.dir_base(base)
        for nombre, tabla in tablas_de_datos(preparada).items():
            self.corrida.guardar_csv(carpeta / nombre, tabla)

    # --- fase 1: búsquedas en TRAIN -----------------------------------------------
    def buscar(self, base: str, preparada: BasePreparada) -> None:
        X_train, y_train, folds = preparada.train
        for numero, clave in enumerate(claves_de(base), start=1):
            etiqueta = f"  [{numero:2}/18] {clave.nombre}"
            if self.corrida.registro(clave).exists():
                try:
                    self.corrida.leer_registro(clave, preparada.huella)
                    self.avisar(f"{etiqueta}: ya estaba terminada")
                    continue
                except ErrorCorrida as error:
                    self.avisar(f"{etiqueta}: se repite. {error}")
            self._invalidar_evaluacion(base)
            busqueda, segundos = ejecutar_busqueda(clave, X_train, y_train, folds)
            datos = resumir_busqueda(busqueda, segundos, preparada.huella)
            datos["sesion"] = self.sesion
            self.corrida.guardar_busqueda(
                clave, pd.DataFrame(busqueda.cv_results_), busqueda.best_estimator_, datos
            )
            self.avisar(f"{etiqueta}: macro-F1 CV {datos['f1_cv']:.4f} en {segundos:.1f} s")

    def _invalidar_evaluacion(self, base: str) -> None:
        self.corrida.seleccion(base).unlink(missing_ok=True)
        self.corrida.evaluacion(base).unlink(missing_ok=True)
        self.corrida.borrar_tablas_finales()

    # --- fase 2: selección sin TEST -------------------------------------------------
    def congelar_seleccion(self, base: str, preparada: BasePreparada) -> dict[str, Any]:
        """Registra ganadores y estrategia; exige las 18 búsquedas terminadas."""
        registros = self.corrida.registros(base, preparada.huella)
        decision = {
            **seleccionar(base, registros),
            "busquedas": {c.nombre: huella_registro(r) for c, r in registros.items()},
        }
        ruta = self.corrida.seleccion(base)
        if ruta.exists():
            previa = self.corrida.leer_json(ruta)
            if {k: v for k, v in previa.items() if k != "congelada"} == decision:
                return previa
            self.corrida.evaluacion(base).unlink(missing_ok=True)
        decision["congelada"] = ahora()
        self.corrida.guardar_json(ruta, decision)
        return decision

    # --- fase 3: evaluación en TEST ---------------------------------------------------
    def abrir_test(self, base: str, preparada: BasePreparada) -> tuple[np.ndarray, np.ndarray]:
        """Entrega TEST solo si la selección congelada corresponde a las 18 búsquedas."""
        if not self.corrida.seleccion(base).exists():
            raise ErrorTestReservado(
                f"TEST de {base} sigue reservado: falta congelar la selección."
            )
        registros = self.corrida.registros(base, preparada.huella)
        congeladas = self.corrida.leer_json(self.corrida.seleccion(base))["busquedas"]
        if congeladas != {c.nombre: huella_registro(r) for c, r in registros.items()}:
            raise ErrorTestReservado(f"TEST de {base} sigue reservado: las búsquedas cambiaron.")
        indices = preparada.particion.indices_test
        return preparada.conjunto.X[indices], preparada.conjunto.y[indices]

    def evaluar(self, base: str, preparada: BasePreparada) -> None:
        """Aplica los 18 pipelines ganadores a TEST, sin volver a ajustar."""
        X_test, y_test = self.abrir_test(base, preparada)
        if self._evaluacion_vigente(base):
            self.avisar(f"  {base}: la evaluación en TEST ya estaba terminada")
            return
        conjunto, filas, archivos = preparada.conjunto, [], {}
        for clave in claves_de(base):
            registro = self.corrida.leer_registro(clave)
            modelo = self.corrida.cargar_modelo(clave)
            with threadpool_limits(limits=HILOS_BLAS):
                inicio = perf_counter()
                predichas = modelo.predict(X_test)
                segundos = perf_counter() - inicio
            confusion = tabla_confusion(y_test, predichas, conjunto.n_clases)
            self.corrida.guardar_csv(
                self.corrida.predicciones(clave),
                tabla_predicciones(conjunto, preparada.particion.indices_test, predichas),
            )
            self.corrida.guardar_csv(self.corrida.confusion(clave), confusion, index=True)
            self.corrida.guardar_csv(
                self.corrida.errores(clave), tabla_errores(confusion, conjunto.nombres_identidades)
            )
            filas.append(
                {
                    **registro,
                    **medir(y_test, predichas, conjunto.n_clases),
                    "tiempo_prediccion_s": segundos,
                }
            )
            for ruta in self.corrida.archivos_evaluacion(clave):
                archivos[ruta.relative_to(self.corrida.ruta).as_posix()] = sha_archivo(ruta)
        self.corrida.guardar_json(
            self.corrida.evaluacion(base),
            {
                "base": base,
                "evaluada": ahora(),
                "seleccion_sha256": sha_archivo(self.corrida.seleccion(base)),
                "archivos": archivos,
                "filas": [{c: fila[c] for c in COLUMNAS_RESUMEN} for fila in filas],
            },
        )
        self.avisar(f"  {base}: 18 pipelines evaluados en TEST ({y_test.size} fotos)")

    def _evaluacion_vigente(self, base: str) -> bool:
        ruta = self.corrida.evaluacion(base)
        if not ruta.exists():
            return False
        evaluacion = self.corrida.leer_json(ruta)
        return evaluacion["seleccion_sha256"] == sha_archivo(self.corrida.seleccion(base)) and all(
            (self.corrida.ruta / relativa).exists()
            and sha_archivo(self.corrida.ruta / relativa) == sha
            for relativa, sha in evaluacion["archivos"].items()
        )

    # --- fase 4: tablas y figuras -------------------------------------------------------
    def consolidar(self) -> None:
        """Escribe el resumen de 36 filas y las comparaciones cuando están ambas bases."""
        pendientes = [b for b in BASES if not self._evaluacion_lista(b)]
        if pendientes:
            self.avisar(
                f"Falta {' y '.join(pendientes)} en la corrida '{self.corrida.nombre}': "
                "el resumen de 36 filas se escribe cuando estén ambas bases."
            )
            return
        resumen, selecciones = armar_resumen(self.corrida)
        self.corrida.guardar_csv(self.corrida.ruta / "resumen_busquedas.csv", resumen)
        for nombre, tabla in construir_tablas(resumen, selecciones).items():
            self.corrida.guardar_csv(self.corrida.ruta / nombre, tabla)
        crear_figuras(self.corrida, resumen, selecciones)
        self.avisar(f"Resultados en {self.corrida.ruta}")

    def _evaluacion_lista(self, base: str) -> bool:
        return self.corrida.seleccion(base).exists() and self._evaluacion_vigente(base)


def resumir_busqueda(busqueda: Any, segundos: float, huella_contexto: str) -> dict[str, Any]:
    """Datos de la búsqueda que pasan al registro; ``best_score_`` es macro-F1 CV."""
    indice = int(busqueda.best_index_)
    return {
        "best_index": indice,
        "mejores_parametros": str(dict(sorted(busqueda.best_params_.items()))),
        "n_candidatos": len(busqueda.cv_results_["params"]),
        "n_folds": int(busqueda.n_splits_),
        "f1_cv": float(busqueda.best_score_),
        "de_cv": float(busqueda.cv_results_["std_test_f1_macro"][indice]),
        "tiempo_busqueda_s": segundos,
        "tiempo_reajuste_s": float(busqueda.refit_time_),
        "contexto_sha256": huella_contexto,
    }


def huella_registro(registro: dict[str, Any]) -> str:
    return sha_json(registro)


def armar_resumen(corrida: Corrida) -> tuple[pd.DataFrame, dict[str, Any]]:
    filas = [f for base in BASES for f in corrida.leer_json(corrida.evaluacion(base))["filas"]]
    selecciones = {base: corrida.leer_json(corrida.seleccion(base)) for base in BASES}
    return pd.DataFrame(filas, columns=COLUMNAS_RESUMEN), selecciones


def tablas_de_datos(preparada: BasePreparada) -> dict[str, pd.DataFrame]:
    """Identidades, partición y folds en tablas legibles."""
    conjunto, particion = preparada.conjunto, preparada.particion
    train, test = particion.indices_train, particion.indices_test
    n = conjunto.n_clases
    identidades = pd.DataFrame(
        {
            "id": np.arange(n),
            "id_original": conjunto.ids_originales,
            "nombre": conjunto.nombres_identidades,
            "fotos": np.bincount(conjunto.y, minlength=n),
            "fotos_train": np.bincount(conjunto.y[train], minlength=n),
            "fotos_test": np.bincount(conjunto.y[test], minlength=n),
        }
    )
    indices = np.concatenate([train, test])
    tabla_particion = pd.DataFrame(
        {
            "conjunto": ["TRAIN"] * train.size + ["TEST"] * test.size,
            "posicion": np.concatenate([np.arange(train.size), np.arange(test.size)]),
            "indice_foto": indices,
            "indice_fuente": conjunto.indices_fuente[indices],
            "id": conjunto.y[indices],
        }
    )
    partes = [
        pd.DataFrame(
            {
                "fold": k,
                "rol": rol,
                "orden": np.arange(posiciones.size),
                "posicion_train": posiciones,
                "indice_foto": train[posiciones],
            }
        )
        for k, par in enumerate(particion.folds)
        for rol, posiciones in zip(("subtrain", "validacion"), par)
    ]
    return {
        "identidades.csv": identidades,
        "particion.csv": tabla_particion,
        "folds.csv": pd.concat(partes, ignore_index=True),
    }
