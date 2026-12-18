"""Archivos de una corrida: dónde queda cada salida y cómo se valida al leerla."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import DIR_RESULTADOS
from src.huellas import sha_archivo, sha_json
from src.modelos import Clave, claves_de

NOMBRE_VALIDO = re.compile(r"[A-Za-z0-9_-]+")
TABLAS_FINALES = (
    "resumen_busquedas.csv",
    "comparacion_estrategias.csv",
    "comparacion_ensambles.csv",
    "comparacion_bases.csv",
)


class ErrorCorrida(RuntimeError):
    """La corrida no existe, está incompleta o no es compatible."""


def ahora() -> str:
    return datetime.now().astimezone().isoformat()


class Corrida:
    """Carpeta ``resultados/<nombre>`` con una subcarpeta por base.

    Cada búsqueda termina cuando existe su registro JSON, que se escribe al
    final y guarda la huella del CSV y del modelo. Sin ese registro, la
    búsqueda se considera pendiente.
    """

    def __init__(self, nombre: str, raiz: Path | None = None) -> None:
        if not NOMBRE_VALIDO.fullmatch(nombre):
            raise ErrorCorrida("El nombre de la corrida solo admite letras, números, '-' y '_'.")
        carpeta = raiz or DIR_RESULTADOS
        # En macOS y Windows "Oficial" y "oficial" serían la misma carpeta.
        for existente in carpeta.glob("*/"):
            if existente.name != nombre and existente.name.lower() == nombre.lower():
                raise ErrorCorrida(f"Ya existe la corrida '{existente.name}'; use otro nombre.")
        self.nombre = nombre
        self.ruta = carpeta / nombre

    # --- rutas -----------------------------------------------------------------
    def dir_base(self, base: str) -> Path:
        return self.ruta / base

    def manifiesto(self, base: str) -> Path:
        return self.dir_base(base) / "manifiesto.json"

    def seleccion(self, base: str) -> Path:
        return self.dir_base(base) / "seleccion_cv.json"

    def evaluacion(self, base: str) -> Path:
        return self.dir_base(base) / "evaluacion.json"

    def registro(self, clave: Clave) -> Path:
        return self.dir_base(clave.base) / "busquedas" / f"{clave.nombre}.json"

    def cv(self, clave: Clave) -> Path:
        return self.dir_base(clave.base) / "cv_results" / f"{clave.nombre}_cv.csv"

    def modelo(self, clave: Clave) -> Path:
        return self.dir_base(clave.base) / "modelos" / f"{clave.nombre}.joblib"

    def predicciones(self, clave: Clave) -> Path:
        return self.dir_base(clave.base) / "predicciones" / f"{clave.nombre}_predicciones.csv"

    def confusion(self, clave: Clave) -> Path:
        return self.dir_base(clave.base) / "confusion" / f"{clave.nombre}_confusion.csv"

    def errores(self, clave: Clave) -> Path:
        return self.dir_base(clave.base) / "errores" / f"{clave.nombre}_errores.csv"

    def archivos_evaluacion(self, clave: Clave) -> list[Path]:
        return [self.predicciones(clave), self.confusion(clave), self.errores(clave)]

    @contextmanager
    def en_uso(self) -> Iterator[None]:
        """Impide que dos ejecuciones escriban a la vez en la misma corrida.

        Usa el bloqueo de SQLite porque el sistema lo libera solo si el proceso
        muere, en cualquier sistema operativo.
        """
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        archivo = self.ruta.parent / f".{self.nombre}.bloqueo"
        conexion = sqlite3.connect(archivo, timeout=0, isolation_level=None)
        try:
            conexion.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            conexion.close()
            raise ErrorCorrida(f"Otra ejecución está usando la corrida '{self.nombre}'.") from None
        try:
            yield
        finally:
            conexion.close()

    # --- escritura y lectura ---------------------------------------------------
    @staticmethod
    def _temporal(ruta: Path) -> Path:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        return ruta.with_name(ruta.name + ".tmp")

    def guardar_json(self, ruta: Path, contenido: Any) -> None:
        temporal = self._temporal(ruta)
        texto = json.dumps(contenido, ensure_ascii=False, indent=2)
        temporal.write_text(texto + "\n", encoding="utf-8")
        os.replace(temporal, ruta)

    def guardar_csv(self, ruta: Path, tabla: pd.DataFrame, **opciones: Any) -> None:
        temporal = self._temporal(ruta)
        tabla.to_csv(temporal, **{"index": False, "lineterminator": "\n", **opciones})
        os.replace(temporal, ruta)

    def guardar_modelo(self, ruta: Path, modelo: Any) -> None:
        temporal = self._temporal(ruta)
        joblib.dump(modelo, temporal, compress=3)
        os.replace(temporal, ruta)

    def leer_json(self, ruta: Path) -> Any:
        try:
            return json.loads(ruta.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ErrorCorrida(f"Falta {ruta.relative_to(self.ruta.parent)}.") from None
        except json.JSONDecodeError:
            raise ErrorCorrida(f"{ruta.relative_to(self.ruta.parent)} está dañado.") from None

    # --- búsquedas -------------------------------------------------------------
    def guardar_busqueda(
        self, clave: Clave, tabla_cv: pd.DataFrame, modelo: Any, datos: dict[str, Any]
    ) -> None:
        """Guarda CSV y modelo y, al final, el registro que los da por terminados."""
        self.registro(clave).unlink(missing_ok=True)
        self.guardar_csv(self.cv(clave), tabla_cv)
        self.guardar_modelo(self.modelo(clave), modelo)
        self.guardar_json(
            self.registro(clave),
            {
                **clave.como_dict(),
                **datos,
                "cv_sha256": sha_archivo(self.cv(clave)),
                "modelo_sha256": sha_archivo(self.modelo(clave)),
                "terminada": ahora(),
            },
        )

    def leer_registro(self, clave: Clave, huella_contexto: str | None = None) -> dict[str, Any]:
        """Registro de una búsqueda terminada; falla si sus archivos cambiaron."""
        registro = self.leer_json(self.registro(clave))
        if {k: registro.get(k) for k in clave.como_dict()} != clave.como_dict():
            raise ErrorCorrida(f"El registro de {clave.nombre} corresponde a otra búsqueda.")
        if huella_contexto is not None and registro.get("contexto_sha256") != huella_contexto:
            raise ErrorCorrida(f"{clave.nombre} se obtuvo con otro contexto.")
        for ruta, campo in ((self.cv(clave), "cv_sha256"), (self.modelo(clave), "modelo_sha256")):
            if not ruta.exists():
                raise ErrorCorrida(f"Falta {ruta.relative_to(self.ruta.parent)}.")
            if sha_archivo(ruta) != registro.get(campo):
                raise ErrorCorrida(f"{ruta.relative_to(self.ruta.parent)} cambió o está dañado.")
        return registro

    def cargar_modelo(self, clave: Clave) -> Any:
        """Carga un pipeline propio después de comprobar su huella."""
        self.leer_registro(clave)
        return joblib.load(self.modelo(clave))

    def contexto(self, base: str) -> dict[str, Any]:
        manifiesto = self.leer_json(self.manifiesto(base))
        if sha_json(manifiesto.get("contexto")) != manifiesto.get("contexto_sha256"):
            raise ErrorCorrida(
                f"El manifiesto de {base} está alterado; la corrida se reemplaza con --rehacer."
            )
        return manifiesto["contexto"]

    # --- estado ----------------------------------------------------------------
    def registros(self, base: str, huella_contexto: str) -> dict[Clave, dict[str, Any]]:
        """Los 18 registros de una base; falla si falta alguno."""
        return {c: self.leer_registro(c, huella_contexto) for c in claves_de(base)}

    def borrar_base(self, base: str) -> None:
        """Elimina una base de esta corrida y las tablas que dependían de ella."""
        if self.dir_base(base).exists():
            shutil.rmtree(self.dir_base(base))
        self.borrar_tablas_finales()

    def borrar_tablas_finales(self) -> None:
        for nombre in TABLAS_FINALES:
            (self.ruta / nombre).unlink(missing_ok=True)
        if (self.ruta / "figuras").exists():
            shutil.rmtree(self.ruta / "figuras")


def listar_corridas(raiz: Path | None = None) -> list[str]:
    """Corridas con nombre válido y al menos una base iniciada, por orden alfabético."""
    carpeta = raiz or DIR_RESULTADOS
    if not carpeta.exists():
        return []
    nombres = {ruta.parent.parent.name for ruta in carpeta.glob("*/*/manifiesto.json")}
    return sorted(n for n in nombres if NOMBRE_VALIDO.fullmatch(n))
