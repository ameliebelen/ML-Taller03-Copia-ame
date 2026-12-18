"""Predicción sobre fotografías de TEST con los pipelines guardados. Nunca entrena."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import CORRIDA_LOCAL
from src.corrida import Corrida, ErrorCorrida
from src.experimento import preparar_base
from src.huellas import diferencias
from src.modelos import Clave


class ArtefactoNoDisponible(RuntimeError):
    """Falta un archivo de la corrida o no corresponde a los datos actuales.

    ``comando`` es la orden de terminal que lo regenera.
    """

    def __init__(self, mensaje: str, comando: str) -> None:
        super().__init__(mensaje)
        self.comando = comando


@dataclass(frozen=True)
class Prediccion:
    """Resultado para una foto de TEST, con la probabilidad de cada identidad."""

    id_real: int
    id_predicho: int
    nombre_real: str
    nombre_predicho: str
    acierto: bool
    coincide_con_guardada: bool
    probabilidades: pd.DataFrame


class ServicioReconocimiento:
    """Una base de una corrida: sus fotos de TEST y sus 18 pipelines."""

    def __init__(self, corrida: Corrida, base: str) -> None:
        self.corrida = corrida
        self.base = base
        try:
            contexto = corrida.contexto(base)
        except ErrorCorrida as error:
            raise self._falta(str(error)) from error
        preparada = preparar_base(base)
        distintos = [
            campo
            for seccion in ("protocolo", "datos", "particion")
            for campo in diferencias(contexto[seccion], preparada.contexto[seccion], seccion)
        ]
        # Un modelo de scikit-learn solo se puede abrir con la versión que lo guardó.
        guardada, actual = (c["versiones"]["scikit-learn"] for c in (contexto, preparada.contexto))
        if guardada != actual:
            distintos.append(f"versión de scikit-learn ({guardada} frente a {actual})")
        if distintos:
            rehacer = " --rehacer" if corrida.nombre == CORRIDA_LOCAL else ""
            raise ArtefactoNoDisponible(
                f"La corrida '{corrida.nombre}' no corresponde a los datos o a la configuración "
                f"actuales: {', '.join(distintos)}.",
                f"python main.py {base} --corrida {CORRIDA_LOCAL}{rehacer}",
            )
        self.conjunto = preparada.conjunto
        self.indices_test = preparada.particion.indices_test
        self.huella = preparada.huella
        self._huella_corrida = corrida.leer_json(corrida.manifiesto(base))["contexto_sha256"]
        self._modelos: dict[tuple[Clave, str], Any] = {}

    def _falta(self, mensaje: str) -> ArtefactoNoDisponible:
        """Se regenera siempre en la corrida local, para no modificar la entregada."""
        return ArtefactoNoDisponible(
            mensaje, f"python main.py {self.base} --corrida {CORRIDA_LOCAL}"
        )

    def modelo_inicial(self) -> Clave:
        """Modelo elegido por validación cruzada, sin mirar TEST."""
        try:
            return Clave(**self.corrida.leer_json(self.corrida.seleccion(self.base))["modelo_web"])
        except ErrorCorrida as error:
            raise self._falta(str(error)) from error

    def predicciones_guardadas(self, clave: Clave) -> pd.DataFrame:
        ruta = self.corrida.predicciones(clave)
        if not ruta.exists():
            raise self._falta(f"Falta {ruta.relative_to(self.corrida.ruta.parent)}.")
        tabla = pd.read_csv(ruta)
        if not np.array_equal(tabla["indice_foto"], self.indices_test):
            raise self._falta(f"{ruta.name} no corresponde a la partición actual.")
        return tabla

    def imagen(self, posicion: int) -> np.ndarray:
        return self.conjunto.images[self._indice_foto(posicion)]

    def predecir(self, posicion: int, clave: Clave) -> Prediccion:
        """Decide con ``predict``; las probabilidades siguen el orden de ``classes_``."""
        foto = self._indice_foto(posicion)
        modelo = self._modelo(clave)
        x = self.conjunto.X[foto : foto + 1]
        predicho = int(modelo.predict(x)[0])
        real = int(self.conjunto.y[foto])
        nombres = self.conjunto.nombres_identidades
        guardada = int(self.predicciones_guardadas(clave)["id_predicho"].iloc[posicion])
        probabilidades = pd.DataFrame(
            {
                "id": modelo.classes_,
                "identidad": [nombres[c] for c in modelo.classes_],
                "probabilidad": modelo.predict_proba(x)[0],
            }
        )
        return Prediccion(
            id_real=real,
            id_predicho=predicho,
            nombre_real=nombres[real],
            nombre_predicho=nombres[predicho],
            acierto=predicho == real,
            coincide_con_guardada=predicho == guardada,
            probabilidades=probabilidades,
        )

    def _modelo(self, clave: Clave) -> Any:
        if clave.base != self.base:
            raise ValueError(f"{clave.nombre} no pertenece a {self.base}.")
        try:
            registro = self.corrida.leer_registro(clave, self._huella_corrida)
            llave = (clave, registro["modelo_sha256"])
            if llave not in self._modelos:
                self._modelos[llave] = self.corrida.cargar_modelo(clave)
        except ErrorCorrida as error:
            raise self._falta(str(error)) from error
        return self._modelos[llave]

    def _indice_foto(self, posicion: int) -> int:
        if not 0 <= posicion < self.indices_test.size:
            raise IndexError(f"TEST tiene {self.indices_test.size} fotos; no existe {posicion}.")
        return int(self.indices_test[posicion])
