#!/usr/bin/env python3
"""Interfaz web: reconoce fotos de TEST con los pipelines ya entrenados.

Uso (con el entorno activado): streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from src.config import (
    BASES,
    CORRIDA_LOCAL,
    CORRIDA_OFICIAL,
    ENSAMBLES,
    ESTRATEGIAS,
    ETIQUETAS,
    REPRESENTACIONES,
)
from src.corrida import Corrida, listar_corridas
from src.interfaz.servicio import ArtefactoNoDisponible, ServicioReconocimiento
from src.modelos import Clave

NOTAS_PROBABILIDAD = {
    "RF": "Promedio de las probabilidades de los árboles.",
    "ADA": "AdaBoost reparte votos ponderados; su escala no es una confianza calibrada.",
    "GB": "Softmax de la puntuación acumulada de cada identidad.",
}


@st.cache_resource(show_spinner="Cargando las fotografías de TEST...", max_entries=2)
def obtener_servicio(corrida: str, base: str, version: int) -> ServicioReconocimiento:
    """``version`` cambia cuando la corrida se regenera y descarta lo anterior."""
    return ServicioReconocimiento(Corrida(corrida), base)


def etiqueta(valor: str) -> str:
    return ETIQUETAS.get(valor, valor)


def elegir_corrida() -> str | None:
    disponibles = listar_corridas()
    if not disponibles:
        return None
    preferida = disponibles.index(CORRIDA_OFICIAL) if CORRIDA_OFICIAL in disponibles else 0
    return st.sidebar.selectbox("Corrida", disponibles, index=preferida)


def elegir_modelo(corrida: str, base: str, inicial: Clave) -> Clave:
    """Los controles llevan la corrida y la base en su clave: al cambiarlas, se reinician."""
    sufijo = f"{corrida}_{base}"
    elecciones = [
        st.sidebar.radio(
            titulo,
            opciones,
            index=opciones.index(elegida),
            format_func=etiqueta,
            key=f"{titulo}_{sufijo}",
        )
        for titulo, opciones, elegida in (
            ("Representación", REPRESENTACIONES, inicial.representacion),
            ("Ensamble", ENSAMBLES, inicial.ensamble),
            ("Búsqueda", ESTRATEGIAS, inicial.estrategia),
        )
    ]
    return Clave(base, *elecciones)


def elegir_foto(servicio: ServicioReconocimiento, clave: Clave) -> int | None:
    tabla = servicio.predicciones_guardadas(clave)
    sufijo = f"{servicio.corrida.nombre}_{clave.base}"
    filtro = st.radio(
        "Fotografías de TEST",
        ["Todas", "Aciertos", "Errores"],
        horizontal=True,
        key=f"filtro_{sufijo}",
    )
    if filtro != "Todas":
        tabla = tabla[tabla["acierto"] == (filtro == "Aciertos")]
    if tabla.empty:
        st.info(f"Este modelo no tiene {filtro.lower()} en TEST.")
        return None
    nombres = tabla["nombre_real"].to_dict()
    ids = tabla["id_real"].to_dict()
    return st.selectbox(
        "Fotografía",
        list(nombres),
        format_func=lambda i: f"TEST {i} · ID {ids[i]} · {nombres[i]}",
        key=f"foto_{sufijo}_{filtro}",
    )


def mostrar_resultado(servicio: ServicioReconocimiento, clave: Clave, posicion: int) -> None:
    prediccion = servicio.predecir(posicion, clave)
    columna_foto, columna_resultado = st.columns([1, 2], gap="large")
    with columna_foto:
        st.image(servicio.imagen(posicion), caption=prediccion.nombre_real, clamp=True, width=260)
    with columna_resultado:
        if prediccion.acierto:
            st.success("Acierto: el ID predicho es el real.")
        else:
            st.error("Error: el ID predicho no es el real.")
        real, predicho = st.columns(2)
        real.metric("ID real", prediccion.id_real)
        real.write(prediccion.nombre_real)
        predicho.metric("ID predicho", prediccion.id_predicho)
        predicho.write(prediccion.nombre_predicho)
        if not prediccion.coincide_con_guardada:
            st.warning("Esta predicción no coincide con la que guardó el experimento.")
    orden = prediccion.probabilidades.sort_values("probabilidad", ascending=False, kind="stable")
    st.subheader("Cinco identidades más probables")
    st.bar_chart(orden.head(5), x="identidad", y="probabilidad", horizontal=True, sort=False)
    st.subheader(f"Probabilidad de las {len(orden)} identidades")
    st.caption(NOTAS_PROBABILIDAD[clave.ensamble])
    st.dataframe(
        orden,
        hide_index=True,
        column_config={
            "probabilidad": st.column_config.ProgressColumn(
                "probabilidad", format="%.4f", min_value=0.0, max_value=1.0
            )
        },
    )


def mostrar_falta(error: ArtefactoNoDisponible) -> None:
    st.error(str(error))
    st.write("La interfaz no entrena modelos. Genérelos desde la terminal con:")
    st.code(error.comando, language="bash")


def main() -> None:
    st.set_page_config(page_title="Ensambles faciales", layout="wide")
    st.title("Reconocimiento de rostros con ensambles")
    corrida = elegir_corrida()
    base = st.sidebar.radio("Base", BASES, format_func=etiqueta)
    if corrida is None:
        mostrar_falta(
            ArtefactoNoDisponible(
                "No hay ninguna corrida en la carpeta resultados/.",
                f"python main.py experimentos --corrida {CORRIDA_LOCAL}",
            )
        )
        return
    try:
        manifiesto = Corrida(corrida).manifiesto(base)
        version = manifiesto.stat().st_mtime_ns if manifiesto.exists() else 0
        servicio = obtener_servicio(corrida, base, version)
        clave = elegir_modelo(corrida, base, servicio.modelo_inicial())
        st.caption(
            f"{etiqueta(base)} · {clave.representacion} · {etiqueta(clave.ensamble)} · "
            f"{etiqueta(clave.estrategia)}. Las {servicio.indices_test.size} fotografías son de "
            "TEST: no participaron del ajuste ni de la selección."
        )
        posicion = elegir_foto(servicio, clave)
        if posicion is not None:
            mostrar_resultado(servicio, clave, posicion)
    except ArtefactoNoDisponible as error:
        mostrar_falta(error)


main()
