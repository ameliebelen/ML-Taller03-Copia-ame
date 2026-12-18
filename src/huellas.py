"""Huellas para saber si datos, particiones, código y entorno siguen siendo los mismos."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from src.config import FRACCION_TEST, N_FOLDS, RAIZ, SEMILLA
from src.modelos import ConjuntoRostros, Particion
from src.protocolo import describir_protocolo

PAQUETES = (
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "joblib",
    "threadpoolctl",
    "pillow",
    "matplotlib",
    "streamlit",
)
PASOS_PIXEL = 4 * 765
# Archivos que determinan lo que aprende cada búsqueda.
CODIGO_PROTOCOLO = ("src/config.py", "src/modelos.py", "src/protocolo.py", "src/datos")


def sha_texto(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def sha_json(contenido: Any) -> str:
    return sha_texto(json.dumps(contenido, sort_keys=True, ensure_ascii=False))


def sha_archivo(ruta: Path) -> str:
    resumen = hashlib.sha256()
    with ruta.open("rb") as archivo:
        while bloque := archivo.read(1 << 20):
            resumen.update(bloque)
    return resumen.hexdigest()


def sha_enteros(*arreglos: np.ndarray) -> str:
    """Huella de arreglos de enteros; distingue forma, orden y separación."""
    resumen = hashlib.sha256()
    for arreglo in arreglos:
        resumen.update(str(arreglo.shape).encode())
        resumen.update(np.ascontiguousarray(arreglo, dtype="<i8").tobytes())
    return resumen.hexdigest()


def huella_datos(conjunto: ConjuntoRostros) -> dict[str, Any]:
    """Huella de X e y en orden, con sus formas y tipos.

    Un píxel de LFW es el promedio de tres canales de 8 bits, o sea un múltiplo
    de 1/765. La huella usa pasos cuatro veces más finos: detecta cualquier foto
    cambiada o movida e ignora el último bit de coma flotante, que puede variar
    entre equipos.
    """
    return {
        "X_sha256": sha_enteros(np.rint(conjunto.X * PASOS_PIXEL)),
        "X_forma": list(conjunto.X.shape),
        "X_tipo": str(conjunto.X.dtype),
        "y_sha256": sha_enteros(conjunto.y),
        "y_forma": list(conjunto.y.shape),
        "y_tipo": str(conjunto.y.dtype),
        "imagen_alto_ancho": list(conjunto.images.shape[1:]),
        "n_clases": conjunto.n_clases,
        "identidades_sha256": sha_json(
            [conjunto.nombres_identidades, [int(i) for i in conjunto.ids_originales]]
        ),
        "indices_fuente_sha256": sha_enteros(conjunto.indices_fuente),
    }


def huella_particion(particion: Particion) -> dict[str, Any]:
    return {
        "train_sha256": sha_enteros(particion.indices_train),
        "test_sha256": sha_enteros(particion.indices_test),
        "folds_sha256": sha_enteros(*[parte for par in particion.folds for parte in par]),
        "n_train": int(particion.indices_train.size),
        "n_test": int(particion.indices_test.size),
        "fraccion_test": FRACCION_TEST,
        "n_folds": N_FOLDS,
        "semilla": SEMILLA,
    }


def huella_codigo() -> str:
    """Huella del código del protocolo, sin depender del tipo de fin de línea."""
    archivos: list[Path] = []
    for relativa in CODIGO_PROTOCOLO:
        ruta = RAIZ / relativa
        archivos.extend(sorted(ruta.glob("*.py")) if ruta.is_dir() else [ruta])
    partes = [[a.relative_to(RAIZ).as_posix(), a.read_text(encoding="utf-8")] for a in archivos]
    return sha_json(partes)


def versiones() -> dict[str, str]:
    return {"python": platform.python_version(), **{p: version(p) for p in PAQUETES}}


def equipo() -> dict[str, Any]:
    """Hardware y sistema operativo, sin nombre de equipo ni de usuario."""
    try:
        memoria = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (AttributeError, OSError, ValueError):  # Windows no tiene sysconf
        memoria = None
    return {
        "procesador": _procesador(),
        "arquitectura": platform.machine(),
        "nucleos": os.cpu_count(),
        "memoria_gib": memoria,
        "sistema": platform.system(),
        "version_sistema": platform.release(),
    }


def _procesador() -> str:
    if platform.system() == "Darwin":
        orden = ["sysctl", "-n", "machdep.cpu.brand_string"]
        salida = subprocess.run(orden, capture_output=True, text=True, check=False)
        if salida.stdout.strip():
            return salida.stdout.strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for linea in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if linea.startswith("model name"):
                return linea.split(":", 1)[1].strip()
    return platform.processor() or "desconocido"


def describir_contexto(conjunto: ConjuntoRostros, particion: Particion) -> dict[str, Any]:
    """Todo lo que debe coincidir para reutilizar una búsqueda ya terminada."""
    n_clases_train = int(np.unique(conjunto.y[particion.indices_train]).size)
    return {
        "protocolo": describir_protocolo(n_clases_train),
        "datos": huella_datos(conjunto),
        "particion": huella_particion(particion),
        "codigo_sha256": huella_codigo(),
        "versiones": versiones(),
        "equipo": equipo(),
    }


def diferencias(esperado: Any, actual: Any, ruta: str = "") -> list[str]:
    """Campos que no coinciden entre dos contextos, con su ruta."""
    if isinstance(esperado, dict) and isinstance(actual, dict):
        salida: list[str] = []
        for campo in sorted(set(esperado) | set(actual)):
            salida += diferencias(
                esperado.get(campo), actual.get(campo), f"{ruta}.{campo}" if ruta else campo
            )
        return salida
    return [] if esperado == actual else [ruta]
