"""Constantes del protocolo y rutas del proyecto.

Los valores del enunciado están fijos en el código a propósito: ni un archivo
``.env`` ni una variable de entorno pueden cambiar la semilla o la partición.
"""

from __future__ import annotations

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_CACHE = RAIZ / "data" / "cache"
DIR_RESULTADOS = RAIZ / "resultados"

# Corrida entregada y corrida por defecto de quien repite los experimentos.
CORRIDA_OFICIAL = "oficial"
CORRIDA_LOCAL = "local"

BASES = ("olivetti", "lfw")
REPRESENTACIONES = ("PCA", "LDA", "Fisherfaces")
ENSAMBLES = ("RF", "ADA", "GB")
ESTRATEGIAS = ("Grid", "Random")

ETIQUETAS = {
    "olivetti": "Olivetti",
    "lfw": "LFW",
    "RF": "Random Forest",
    "ADA": "AdaBoost",
    "GB": "Gradient Boosting",
    "Grid": "GridSearchCV",
    "Random": "RandomizedSearchCV",
}

# Partición y validación cruzada.
SEMILLA = 42
FRACCION_TEST = 0.25
N_FOLDS = 3
N_ITER_RANDOM = 6

# Con n_jobs=1 y un hilo de BLAS todo corre en serie y los tiempos son comparables.
HILOS_BLAS = 1

# Representaciones de dimensión fija: solo se optimiza el ensamble.
D_PCA = 20
D_LDA_MAX = 20
D_PCA_FISHERFACES = 100

# Selección de identidades en LFW.
LFW_MIN_FOTOS = 20
LFW_MAX_IDENTIDADES = 50
LFW_RESIZE = 0.5

# Criterio de costo, fijado antes de la primera corrida: un punto de macro-F1 de
# validación es lo máximo que se acepta perder por evaluar la mitad de candidatos.
TOLERANCIA_F1 = 0.01
