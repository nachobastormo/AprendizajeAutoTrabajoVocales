"""Numeración automática de versiones de los modelos entrenados.

Cada entrenamiento crea una versión nueva sin sobrescribir las anteriores:
    modelos/<modelo>_v<N>.keras
    resultados/<modelo>_v<N>/

Una versión está *completa* cuando tiene su `.keras` y su `metricas.json`. Si un
entrenamiento se cancela a medias puede quedar un `.keras` sin resultados: esa
versión no se usa en la demo ni en la comparativa, pero su número no se reutiliza.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parents[1]

from config import entrenamiento as cfg  # noqa: E402

CARPETA_MODELOS = RAIZ_PROYECTO / cfg.CARPETA_MODELOS
CARPETA_RESULTADOS = RAIZ_PROYECTO / cfg.CARPETA_RESULTADOS


def nombre_versionado(modelo: str, version: int) -> str:
    """`cnn_propia`, 3 -> `cnn_propia_v3` (nombre de fichero y de carpeta)."""
    return f"{modelo}_v{version}"


def etiqueta(modelo: str, version: int) -> str:
    """`cnn_propia`, 3 -> `cnn_propia (iter. 3)` (texto para leyendas y títulos).

    Se usa "iter." en lugar de "v" para no confundir nuestra versión con el "V2"
    que forma parte del nombre de arquitecturas como MobileNetV2 o ResNet50V2.
    """
    return f"{modelo} (iter. {version})"


def ruta_modelo(modelo: str, version: int) -> Path:
    return CARPETA_MODELOS / f"{nombre_versionado(modelo, version)}.keras"


def carpeta_resultados(modelo: str, version: int) -> Path:
    return CARPETA_RESULTADOS / nombre_versionado(modelo, version)


def _versiones_en(carpeta: Path, modelo: str, sufijo: str) -> set[int]:
    patron = re.compile(rf"^{re.escape(modelo)}_v(\d+){re.escape(sufijo)}$")
    if not carpeta.exists():
        return set()
    return {int(m.group(1)) for p in carpeta.iterdir() if (m := patron.match(p.name))}


def versiones_completas(modelo: str) -> list[int]:
    """Versiones con modelo `.keras` y `metricas.json`, ordenadas de menor a mayor."""
    con_modelo = _versiones_en(CARPETA_MODELOS, modelo, ".keras")
    con_resultados = {
        v
        for v in _versiones_en(CARPETA_RESULTADOS, modelo, "")
        if (carpeta_resultados(modelo, v) / "metricas.json").exists()
    }
    return sorted(con_modelo & con_resultados)


def ultima_version(modelo: str) -> int | None:
    """Última versión completa del modelo, o None si no hay ninguna."""
    versiones = versiones_completas(modelo)
    return versiones[-1] if versiones else None


def siguiente_version(modelo: str) -> int:
    """Número para un entrenamiento nuevo: uno más que cualquier versión existente."""
    existentes = _versiones_en(CARPETA_MODELOS, modelo, ".keras") | _versiones_en(
        CARPETA_RESULTADOS, modelo, ""
    )
    return max(existentes, default=0) + 1


def anadir_argumento_version(parser: argparse.ArgumentParser, varias: bool = False) -> None:
    """Añade `--version MODELO=N` (repetible) a un script."""
    ayuda = (
        "Versión concreta de un modelo, por ejemplo `--version cnn_propia=2`. "
        "Por defecto se usa la última versión de cada modelo."
    )
    if varias:
        ayuda += (
            " Se puede repetir el mismo modelo para comparar versiones: "
            "`--version cnn_propia=2 --version cnn_propia=3`."
        )
    parser.add_argument("--version", action="append", default=[], metavar="MODELO=N", help=ayuda)


def parsear_versiones(valores: list[str], modelos_validos: tuple[str, ...]) -> dict[str, list[int]]:
    """Convierte `["cnn_propia=2", "cnn_propia=3"]` en `{"cnn_propia": [2, 3]}` validando cada entrada."""
    elegidas: dict[str, list[int]] = {}
    for valor in valores:
        modelo, _, numero = valor.partition("=")
        modelo = modelo.strip().lower()
        if modelo not in modelos_validos or not numero.strip().isdigit():
            raise SystemExit(
                f"Versión no válida: '{valor}'. Formato: MODELO=N, con MODELO en {modelos_validos}."
            )
        version = int(numero)
        if version not in versiones_completas(modelo):
            raise SystemExit(
                f"No existe la versión {version} de {modelo}. "
                f"Disponibles: {versiones_completas(modelo) or 'ninguna'}."
            )
        if version not in elegidas.setdefault(modelo, []):
            elegidas[modelo].append(version)
    return elegidas


def resolver_versiones(modelo: str, elegidas: dict[str, list[int]]) -> list[int]:
    """Versiones elegidas con `--version` o, si no se indicó ninguna, la última completa."""
    if modelo in elegidas:
        return elegidas[modelo]
    ultima = ultima_version(modelo)
    return [ultima] if ultima is not None else []
