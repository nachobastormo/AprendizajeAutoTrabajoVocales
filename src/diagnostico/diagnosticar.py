"""Punto de entrada del diagnóstico de fallos de los modelos de vocales LSE.

Uso desde la raíz del proyecto (con `.venv` activado):
    python src/diagnostico/diagnosticar.py                          # todas las secciones
    python src/diagnostico/diagnosticar.py --seccion datos          # solo brillo y balance
    python src/diagnostico/diagnosticar.py --seccion modelo --version cnn_propia=5
    python src/diagnostico/diagnosticar.py --seccion webcam         # requiere registro de la demo
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
os.chdir(RAIZ_PROYECTO)
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import diagnostico as cfg_diag  # noqa: E402
from src import versiones  # noqa: E402
from src.diagnostico import analisis_datos, analisis_webcam  # noqa: E402

MODELOS_VALIDOS = ("cnn_propia", "mobilenetv2", "resnet50")
SECCIONES = ("datos", "modelo", "webcam", "todas")


def parsear_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gráficas de diagnóstico de fallos de los modelos.")
    parser.add_argument("--seccion", choices=SECCIONES, default="todas")
    parser.add_argument(
        "--modelo",
        choices=MODELOS_VALIDOS,
        default=cfg_diag.MODELO_ANALIZADO,
        help="Modelo a analizar en la sección `modelo`.",
    )
    versiones.anadir_argumento_version(parser)
    return parser.parse_args()


def main() -> None:
    args = parsear_argumentos()
    salida = RAIZ_PROYECTO / cfg_diag.CARPETA_SALIDA
    secciones = ("datos", "modelo", "webcam") if args.seccion == "todas" else (args.seccion,)

    elegidas = versiones.parsear_versiones(args.version, MODELOS_VALIDOS)

    if "datos" in secciones:
        print("== Datos ==")
        analisis_datos.ejecutar(salida)

    if "modelo" in secciones:
        from src.diagnostico import analisis_modelo

        version = versiones.resolver_versiones(args.modelo, elegidas)
        if not version:
            raise SystemExit(f"No hay ninguna versión completa de {args.modelo}.")
        print(f"== Modelo {versiones.etiqueta(args.modelo, version[0])} ==")
        analisis_modelo.ejecutar(salida, args.modelo, version[0])

    if "webcam" in secciones:
        print("== Webcam ==")
        analisis_webcam.ejecutar(salida)


if __name__ == "__main__":
    main()
