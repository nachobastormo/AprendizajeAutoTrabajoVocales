"""Evaluación comparativa de los modelos entrenados para la memoria del proyecto.

Lee `resultados/<modelo>_v<N>/metricas.json` e `historial.csv` (generados por
`src/entrenamiento/entrenar.py`) de la última versión de cada modelo, o de las
versiones indicadas con `--version`, y guarda en `resultados/comparativa/`:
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

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import entrenamiento as cfg  # noqa: E402
from src import versiones  # noqa: E402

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


def construir_tabla_comparativa(metricas: list[dict]) -> pd.DataFrame:
    filas = []
    for m in metricas:
        filas.append(
            {
                "modelo": m["etiqueta"],
                "version": m["version"],
                "estrategia": m["estrategia"],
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
    for nombre, df in historiales.items():
        ejes[0].plot(df["epoch"], df["val_accuracy"], marker="o", label=nombre)
        ejes[1].plot(df["epoch"], df["val_loss"], marker="o", label=nombre)

    ejes[0].set_title("Validation Accuracy por época")
    ejes[0].set_xlabel("Época")
    ejes[0].set_ylabel("Val Accuracy")
    ejes[0].set_ylim(0, 1.05)
    ejes[0].grid(True, alpha=0.3)
    ejes[0].legend()

    ejes[1].set_title("Validation Loss por época")
    ejes[1].set_xlabel("Época")
    ejes[1].set_ylabel("Val Loss")
    ejes[1].grid(True, alpha=0.3)
    ejes[1].legend()

    fig.suptitle("Comparativa de curvas de aprendizaje (Validation)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)


def graficar_barras_comparativas(df_comp: pd.DataFrame, ruta_png: Path) -> None:
    fig, ejes = plt.subplots(2, 2, figsize=(12, 8.5))
    colores = sns.color_palette("Set2", n_colors=len(df_comp))

    # 1. Test Accuracy
    barras = ejes[0, 0].bar(df_comp["modelo"], df_comp["test_accuracy_pct"], color=colores)
    ejes[0, 0].set_title("Test Accuracy (%)")
    ejes[0, 0].set_ylim(0, 108)
    ejes[0, 0].bar_label(barras, fmt="%.2f%%", padding=3)
    ejes[0, 0].grid(axis="y", alpha=0.3)

    # 2. Test F1 Macro
    barras = ejes[0, 1].bar(df_comp["modelo"], df_comp["test_f1_macro_pct"], color=colores)
    ejes[0, 1].set_title("Test F1-Score Macro (%)")
    ejes[0, 1].set_ylim(0, 108)
    ejes[0, 1].bar_label(barras, fmt="%.2f%%", padding=3)
    ejes[0, 1].grid(axis="y", alpha=0.3)

    # 3. Tiempo de entrenamiento
    barras = ejes[1, 0].bar(df_comp["modelo"], df_comp["tiempo_min"], color=colores)
    ejes[1, 0].set_title("Tiempo de entrenamiento (min)")
    ejes[1, 0].bar_label(barras, fmt="%.2f min", padding=3)
    ejes[1, 0].grid(axis="y", alpha=0.3)

    # 4. Parámetros totales (millones)
    params_m = df_comp["parametros_totales"] / 1e6
    barras = ejes[1, 1].bar(df_comp["modelo"], params_m, color=colores)
    ejes[1, 1].set_title("Parámetros totales (millones)")
    ejes[1, 1].bar_label(barras, fmt="%.2f M", padding=3)
    ejes[1, 1].grid(axis="y", alpha=0.3)

    fig.suptitle("Comparativa global de los modelos en Test", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)


def graficar_matrices_lado_a_lado(metricas: list[dict], ruta_png: Path) -> None:
    n = len(metricas)
    fig, ejes = plt.subplots(1, n, figsize=(6 * n, 5.2))
    if n == 1:
        ejes = [ejes]

    for ax, m in zip(ejes, metricas):
        cm = np.array(m["matriz_confusion"])
        clases = m["dataset"]["clases"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=clases,
            yticklabels=clases,
            cbar=False,
            ax=ax,
        )
        acc = m["test_accuracy"] * 100.0
        ax.set_title(f"{m['etiqueta']}\n(Test Acc: {acc:.2f}%)", fontweight="bold")
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")

    fig.suptitle("Matrices de confusión en Test", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)


def generar_comparativa(elegidas: dict[str, list[int]] | None = None) -> None:
    carpeta_resultados = RAIZ_PROYECTO / cfg.CARPETA_RESULTADOS
    metricas, historiales = cargar_resultados_disponibles(elegidas or {})

    if not metricas:
        print(
            "No se encontraron resultados todavía en `resultados/`.\n"
            "Entrena primero al menos un modelo con:\n"
            "  python src/entrenamiento/entrenar.py --modelo cnn_propia"
        )
        return

    carpeta_comparativa = carpeta_resultados / "comparativa"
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
