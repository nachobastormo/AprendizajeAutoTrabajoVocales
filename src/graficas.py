"""Funciones de dibujo compartidas por entrenamiento, evaluación y diagnóstico."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def guardar(fig: plt.Figure, ruta: Path, titulo: str | None = None) -> None:
    """Pone el título general (si lo hay), guarda la figura a 150 ppp y la cierra."""
    if titulo:
        fig.suptitle(titulo, fontsize=13, fontweight="bold")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def matriz_confusion(
    ax: plt.Axes,
    matriz: np.ndarray,
    clases: list[str],
    titulo: str,
    porcentajes: bool = False,
) -> None:
    """Mapa de calor de la matriz. Con `porcentajes`, cada celda lleva también el % de su fila
    y se añade la barra de color."""
    anotaciones = True
    if porcentajes:
        pct = matriz / np.maximum(matriz.sum(axis=1, keepdims=True), 1) * 100.0
        anotaciones = np.vectorize(lambda n, p: f"{n}\n({p:.1f}%)")(matriz, pct)
    sns.heatmap(
        matriz,
        annot=anotaciones,
        fmt="" if porcentajes else "d",
        cmap="Blues",
        xticklabels=clases,
        yticklabels=clases,
        cbar=porcentajes,
        ax=ax,
    )
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(titulo, fontweight="bold")


def curvas(
    ax: plt.Axes,
    series: dict[str, pd.Series],
    titulo: str,
    eje_y: str,
    limite_y: tuple[float, float] | None = None,
) -> None:
    """Una línea por serie; el índice de cada serie es la época."""
    for nombre, serie in series.items():
        ax.plot(serie.index, serie.values, marker="o", label=nombre)
    ax.set_title(titulo)
    ax.set_xlabel("Época")
    ax.set_ylabel(eje_y)
    if limite_y:
        ax.set_ylim(*limite_y)
    ax.grid(True, alpha=0.3)
    ax.legend()
