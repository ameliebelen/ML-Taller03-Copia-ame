#!/usr/bin/env python3
"""Punto de entrada del laboratorio. Ejemplos en el README.

python main.py datos          # descarga y valida Olivetti y LFW
python main.py experimentos   # 36 búsquedas, evaluación, tablas y figuras
python main.py verificar      # comprueba una corrida terminada
"""

from __future__ import annotations

import argparse
import sys

from src.config import BASES, CORRIDA_LOCAL, CORRIDA_OFICIAL
from src.corrida import Corrida, ErrorCorrida
from src.experimento import Experimento, preparar_base
from src.verificacion import verificar


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Laboratorio 03: ensambles sobre embeddings faciales."
    )
    etapas = parser.add_subparsers(dest="etapa", required=True)
    etapas.add_parser("datos", help="descarga si falta y valida ambas bases")
    for nombre, ayuda in (
        ("experimentos", "ejecuta el protocolo completo en Olivetti y LFW"),
        ("olivetti", "ejecuta solo las 18 búsquedas de Olivetti"),
        ("lfw", "ejecuta solo las 18 búsquedas de LFW"),
    ):
        etapa = etapas.add_parser(nombre, help=ayuda)
        etapa.add_argument(
            "--corrida",
            default=CORRIDA_LOCAL,
            help=f"carpeta dentro de resultados/ (por defecto, {CORRIDA_LOCAL})",
        )
        etapa.add_argument(
            "--rehacer", action="store_true", help="borra esa base de la corrida y parte de cero"
        )
    etapa = etapas.add_parser("verificar", help="comprueba los resultados de una corrida")
    etapa.add_argument(
        "--corrida",
        default=CORRIDA_OFICIAL,
        help=f"carpeta dentro de resultados/ (por defecto, {CORRIDA_OFICIAL})",
    )
    return parser


def mostrar_datos() -> None:
    for base in BASES:
        preparada = preparar_base(base)
        datos, particion = preparada.contexto["datos"], preparada.contexto["particion"]
        alto, ancho = datos["imagen_alto_ancho"]
        print(
            f"{base}: X {tuple(datos['X_forma'])}  identidades {datos['n_clases']}  "
            f"imagen {alto}x{ancho}  TRAIN {particion['n_train']}  TEST {particion['n_test']}  "
            f"huella X {datos['X_sha256'][:12]}"
        )


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    try:
        if args.etapa == "datos":
            mostrar_datos()
        elif args.etapa == "verificar":
            corrida = Corrida(args.corrida)
            if not corrida.ruta.exists():
                raise ErrorCorrida(f"No existe la corrida '{args.corrida}' en resultados/.")
            faltan = [b for b in BASES if not corrida.manifiesto(b).exists()]
            if faltan:
                raise ErrorCorrida(
                    f"La corrida '{args.corrida}' no tiene {' ni '.join(faltan)}. "
                    "Se verifican corridas con ambas bases."
                )
            return 0 if verificar(corrida) else 1
        else:
            bases = BASES if args.etapa == "experimentos" else (args.etapa,)
            Experimento(Corrida(args.corrida)).ejecutar(bases, rehacer=args.rehacer)
    except ErrorCorrida as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(
            "\nInterrumpido. Al repetir el comando, sin --rehacer, se continúa desde la última "
            "búsqueda terminada.",
            file=sys.stderr,
        )
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
