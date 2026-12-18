"""Cargadores de rostros y partición estratificada."""

from src.datos.base import CargadorRostros, validar_conjunto
from src.datos.lfw import CargadorLFW
from src.datos.olivetti import CargadorOlivetti
from src.modelos import ConjuntoRostros

CARGADORES: dict[str, type[CargadorRostros]] = {
    "olivetti": CargadorOlivetti,
    "lfw": CargadorLFW,
}


def cargar_base(base: str) -> ConjuntoRostros:
    """Carga una base desde la caché local; la descarga solo si falta."""
    return CARGADORES[base]().cargar()


__all__ = [
    "CARGADORES",
    "CargadorLFW",
    "CargadorOlivetti",
    "CargadorRostros",
    "cargar_base",
    "validar_conjunto",
]
