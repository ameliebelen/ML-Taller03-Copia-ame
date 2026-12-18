"""Métricas de TEST, calculadas siempre desde las predicciones por fotografía."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.modelos import ConjuntoRostros


def tabla_predicciones(
    conjunto: ConjuntoRostros, indices_test: np.ndarray, predichas: np.ndarray
) -> pd.DataFrame:
    """Una fila por foto de TEST, en el orden de la partición."""
    nombres = np.asarray(conjunto.nombres_identidades)
    reales = conjunto.y[indices_test]
    return pd.DataFrame(
        {
            "posicion_test": np.arange(indices_test.size),
            "indice_foto": indices_test,
            "id_real": reales,
            "id_predicho": predichas,
            "nombre_real": nombres[reales],
            "nombre_predicho": nombres[predichas],
            "acierto": reales == predichas,
        }
    )


def medir(reales: np.ndarray, predichas: np.ndarray, n_clases: int) -> dict[str, float]:
    f1 = f1_score(reales, predichas, labels=np.arange(n_clases), average="macro", zero_division=0)
    return {"f1_test": float(f1), "accuracy_test": float(accuracy_score(reales, predichas))}


def tabla_confusion(reales: np.ndarray, predichas: np.ndarray, n_clases: int) -> pd.DataFrame:
    """Conteos con los ID reales en filas y los predichos en columnas."""
    clases = np.arange(n_clases)
    matriz = confusion_matrix(reales, predichas, labels=clases)
    tabla = pd.DataFrame(matriz, index=clases, columns=[str(c) for c in clases])
    tabla.index.name = "id_real"
    return tabla


def tabla_errores(confusion: pd.DataFrame, nombres: list[str]) -> pd.DataFrame:
    """Soporte, aciertos y confusiones de cada identidad."""
    matriz = confusion.to_numpy()
    filas = []
    for k, conteos in enumerate(matriz):
        otras = [(int(n), j) for j, n in enumerate(conteos) if n and j != k]
        otras.sort(key=lambda par: (-par[0], par[1]))
        soporte = int(conteos.sum())
        errores = soporte - int(conteos[k])
        filas.append(
            {
                "id": k,
                "nombre": nombres[k],
                "soporte": soporte,
                "aciertos": int(conteos[k]),
                "errores": errores,
                "tasa_error": errores / soporte,
                "recibidas_de_otras": int(matriz[:, k].sum() - conteos[k]),
                "confundida_con": "; ".join(f"{j}:{n}" for n, j in otras),
            }
        )
    return pd.DataFrame(filas)
