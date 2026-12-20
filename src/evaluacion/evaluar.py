"""Evaluación comparativa de los modelos entrenados para la memoria del proyecto.

Lee `resultados/entrenamiento/<modelo>_v<N>/metricas.json` e `historial.csv` (generados por
`src/entrenamiento/entrenar.py`) de la última versión de cada modelo, o de las
versiones indicadas con `--version`, y guarda en `resultados/evaluacion/comparativa/`:
- Tabla comparativa en consola y en `comparativa_modelos.csv`
- `curvas.png` (Accuracy y Loss en validación)
- `metricas.png` (Accuracy, F1 Macro, Tiempo y Parámetros)
- `matrices_confusion.png` (matrices lado a lado)
- Desglose específico de errores entre las vocales similares A, E y O.

Las leyendas, títulos y la tabla indican la versión de cada modelo (`cnn_propia (iter. 3)`).

Uso:
    python src/evaluacion/evaluar.py                                  # última versión de cada modelo
    python src/evaluacion/evaluar.py --version cnn_propia=2           # cnn_propia v2 + últimas de los demás
    python src/evaluacion/evaluar.py --version cnn_propia=2 --version cnn_propia=3   # comparar versiones
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import entrenamiento as cfg  # noqa: E402
from src import graficas, versiones  # noqa: E402
from src.graficas import plt  # noqa: E402

MODELOS_DISPONIBLES = ("cnn_propia", "mobilenetv2", "resnet50")


def cargar_resultados_disponibles(
    elegidas: dict[str, list[int]],
) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    """Carga métricas e historiales de las versiones elegidas (por defecto, la última de cada modelo).

    Cada métrica incluye `version` y `etiqueta` (`cnn_propia (iter. 3)`) para leyendas y tablas.
    """
    metricas = []
    historiales = {}
    for nombre in MODELOS_DISPONIBLES:
        for version in versiones.resolver_versiones(nombre, elegidas):
            carpeta = versiones.carpeta_resultados(nombre, version)
            with open(carpeta / "metricas.json", "r", encoding="utf-8") as f:
                m = json.load(f)
            m["version"] = version
            m["etiqueta"] = versiones.etiqueta(nombre, version)
            metricas.append(m)
            ruta_csv = carpeta / "historial.csv"
            if ruta_csv.exists():
                historiales[m["etiqueta"]] = pd.read_csv(ruta_csv)
    return metricas, historiales


def _descripcion_test(split: dict) -> str:
    """Qué fotos forman el Test: una persona, unas sesiones o fotos al azar."""
    if split.get("persona_test"):
        return f"persona {split['persona_test']}"
    if split.get("sesiones_test"):
        return "sesiones " + " + ".join(s.split("_")[0] for s in split["sesiones_test"])
    return "fotos al azar"


def construir_tabla_comparativa(metricas: list[dict]) -> pd.DataFrame:
    filas = []
    for m in metricas:
        filas.append(
            {
                "modelo": m["etiqueta"],
                "version": m["version"],
                "estrategia": m["estrategia"],
                "test": _descripcion_test(m["hiperparametros"].get("split", {})),
                "tamano_px": m["hiperparametros"]["tamano_imagen"][0],
                "test_accuracy_pct": round(m["test_accuracy"] * 100.0, 2),
                "test_f1_macro_pct": round(m["test_f1_macro"] * 100.0, 2),
                "test_f1_weighted_pct": round(m["test_f1_weighted"] * 100.0, 2),
                "test_loss": round(m["test_loss"], 4),
                "mejor_val_accuracy_pct": round(m["mejor_val_accuracy"] * 100.0, 2),
                "epocas_ejecutadas": m["hiperparametros"]["epocas_ejecutadas"],
                "tiempo_min": m["tiempo_entrenamiento_min"],
                "parametros_totales": m["parametros"]["parametros_totales"],
                "parametros_entrenables": m["parametros"]["parametros_entrenables"],
                "errores_AEO": m["errores_AEO"]["total_errores_AEO"],
                "errores_totales": m["errores_AEO"]["total_errores_globales"],
            }
        )
    return pd.DataFrame(filas)


def graficar_curvas_comparativas(historiales: dict[str, pd.DataFrame], ruta_png: Path) -> None:
    if not historiales:
        return
    fig, ejes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, columna, titulo, eje_y, limite in (
        (ejes[0], "val_accuracy", "Validation Accuracy por época", "Val Accuracy", (0, 1.05)),
        (ejes[1], "val_loss", "Validation Loss por época", "Val Loss", None),
    ):
        series = {nombre: df.set_index("epoch")[columna] for nombre, df in historiales.items()}
        graficas.curvas(ax, series, titulo, eje_y, limite)
    graficas.guardar(fig, ruta_png, "Comparativa de curvas de aprendizaje (Validation)")


def graficar_barras_comparativas(df_comp: pd.DataFrame, ruta_png: Path) -> None:
    fig, ejes = plt.subplots(2, 2, figsize=(12, 8.5))
    colores = sns.color_palette("Set2", n_colors=len(df_comp))
    paneles = [
        (df_comp["test_accuracy_pct"], "Test Accuracy (%)", "%.2f%%", True),
        (df_comp["test_f1_macro_pct"], "Test F1-Score Macro (%)", "%.2f%%", True),
        (df_comp["tiempo_min"], "Tiempo de entrenamiento (min)", "%.2f min", False),
        (df_comp["parametros_totales"] / 1e6, "Parámetros totales (millones)", "%.2f M", False),
    ]
    for ax, (valores, titulo, formato, es_porcentaje) in zip(ejes.flat, paneles):
        barras = ax.bar(df_comp["modelo"], valores, color=colores)
        ax.set_title(titulo)
        ax.bar_label(barras, fmt=formato, padding=3)
        ax.grid(axis="y", alpha=0.3)
        if es_porcentaje:
            ax.set_ylim(0, 108)
    graficas.guardar(fig, ruta_png, "Comparativa global de los modelos en Test")


def graficar_matrices_lado_a_lado(metricas: list[dict], ruta_png: Path) -> None:
    fig, ejes = plt.subplots(1, len(metricas), figsize=(6 * len(metricas), 5.2), squeeze=False)
    for ax, m in zip(ejes[0], metricas):
        titulo = f"{m['etiqueta']}\n(Test Acc: {m['test_accuracy'] * 100:.2f}%)"
        graficas.matriz_confusion(ax, np.array(m["matriz_confusion"]), m["dataset"]["clases"], titulo)
    graficas.guardar(fig, ruta_png, "Matrices de confusión en Test")


def generar_comparativa(elegidas: dict[str, list[int]] | None = None) -> None:
    metricas, historiales = cargar_resultados_disponibles(elegidas or {})

    if not metricas:
        print(
            f"No se encontraron resultados todavía en `{cfg.CARPETA_ENTRENAMIENTOS}/`.\n"
            "Entrena primero al menos un modelo con:\n"
            "  python src/entrenamiento/entrenar.py --modelo cnn_propia"
        )
        return

    carpeta_comparativa = RAIZ_PROYECTO / cfg.CARPETA_EVALUACION / "comparativa"
    carpeta_comparativa.mkdir(parents=True, exist_ok=True)

    df_comp = construir_tabla_comparativa(metricas)
    ruta_csv = carpeta_comparativa / "comparativa_modelos.csv"
    df_comp.to_csv(ruta_csv, index=False)

    graficar_curvas_comparativas(historiales, carpeta_comparativa / "curvas.png")
    graficar_barras_comparativas(df_comp, carpeta_comparativa / "metricas.png")
    graficar_matrices_lado_a_lado(
        metricas, carpeta_comparativa / "matrices_confusion.png"
    )

    print("Versiones comparadas: " + ", ".join(m["etiqueta"] for m in metricas))
    print("=" * 80)
    print("TABLA COMPARATIVA DE MODELOS (TEST)")
    print("=" * 80)
    print(df_comp.to_string(index=False))

    print("\n" + "=" * 80)
    print("ANÁLISIS ESPECÍFICO DE CONFUSIÓN ENTRE VOCALES SIMILARES (A, E, O)")
    print("=" * 80)
    for m in metricas:
        err = m["errores_AEO"]
        print(
            f"  {m['etiqueta']:24s} | Total errores: {err['total_errores_globales']:3d} "
            f"| Errores entre A/E/O: {err['total_errores_AEO']:3d} "
            f"(A->E:{err['A_como_E']}, E->A:{err['E_como_A']}, "
            f"A->O:{err['A_como_O']}, O->A:{err['O_como_A']}, "
            f"E->O:{err['E_como_O']}, O->E:{err['O_como_E']})"
        )

    print(f"\nArchivos guardados en: {carpeta_comparativa}")


def parsear_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compara los modelos entrenados (por defecto, la última versión de cada uno)."
    )
    versiones.anadir_argumento_version(parser, varias=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parsear_argumentos()
    generar_comparativa(versiones.parsear_versiones(args.version, MODELOS_DISPONIBLES))
