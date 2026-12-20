"""Diagnóstico de la prueba en directo a partir de `registro_webcam.csv`.

Requiere haber grabado una sesión con la tecla `G` de `demo_webcam.py` y haber
marcado la vocal real. Genera en `resultados/diagnostico/webcam/`:
- `matriz_por_condicion.png`: matrices real/predicha separadas por condición de luz
- `aciertos_por_vocal.csv`: porcentaje de acierto por vocal, modelo y condición
- `probabilidades_tiempo.png`: probabilidad de cada vocal a lo largo de cada sesión marcada
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import diagnostico as cfg_diag  # noqa: E402
from config import entrenamiento as cfg  # noqa: E402
from src import graficas  # noqa: E402

from src.graficas import plt  # noqa: E402


def cargar_registro() -> pd.DataFrame | None:
    ruta = RAIZ_PROYECTO / cfg_diag.ARCHIVO_REGISTRO_WEBCAM
    if not ruta.exists():
        return None
    df = pd.read_csv(ruta, dtype={"vocal_real": str})
    df["vocal_real"] = df["vocal_real"].fillna("")
    return df[df["vocal_real"].isin(cfg.VOCALES_VALIDAS)].reset_index(drop=True)


def grafica_matriz_por_condicion(df: pd.DataFrame, carpeta: Path) -> None:
    clases = cfg.VOCALES_VALIDAS
    condiciones = sorted(df["condicion_luz"].unique())
    fig, ejes = plt.subplots(1, len(condiciones), figsize=(5 * len(condiciones), 4.5), squeeze=False)
    for ax, condicion in zip(ejes[0], condiciones):
        sub = df[df["condicion_luz"] == condicion]
        matriz = confusion_matrix(sub["vocal_real"], sub["vocal_predicha"], labels=clases)
        graficas.matriz_confusion(ax, matriz, clases, f"{condicion} (n={len(sub)})")
    graficas.guardar(fig, carpeta / "matriz_por_condicion.png")


def tabla_aciertos(df: pd.DataFrame, carpeta: Path) -> pd.DataFrame:
    df = df.assign(acierto=(df["vocal_real"] == df["vocal_predicha"]).astype(float) * 100)
    tabla = (
        df.groupby(["modelo", "version", "condicion_luz", "vocal_real"])["acierto"]
        .agg(["mean", "count"])
        .round(1)
        .reset_index()
        .rename(columns={"mean": "acierto_pct", "count": "fotogramas"})
    )
    tabla.to_csv(carpeta / "aciertos_por_vocal.csv", index=False)
    return tabla


def grafica_probabilidades(df: pd.DataFrame, carpeta: Path) -> None:
    clases = cfg.VOCALES_VALIDAS
    sesiones = list(df.groupby(["sesion", "modelo", "version"], sort=True))
    n = len(sesiones)
    columnas = min(3, n)
    filas = int(np.ceil(n / columnas))
    fig, ejes = plt.subplots(filas, columnas, figsize=(5 * columnas, 3.2 * filas), squeeze=False)
    for ax in ejes.flat:
        ax.axis("off")

    for ax, ((sesion, modelo, version), sub) in zip(ejes.flat, sesiones):
        ax.axis("on")
        t = np.arange(len(sub))
        for vocal in clases:
            ax.plot(t, sub[f"p_{vocal}"].to_numpy(), label=vocal, linewidth=1.2)
        ax.set_ylim(0, 1)
        ax.set_title(f"{modelo} v{version} · {sesion}", fontsize=9)
        ax.set_xlabel("Fotograma")
        ax.set_ylabel("Probabilidad")
    ejes.flat[0].legend(fontsize=7, ncol=5, loc="upper right")
    graficas.guardar(fig, carpeta / "probabilidades_tiempo.png")


def ejecutar(carpeta_salida: Path) -> None:
    carpeta = carpeta_salida / "webcam"
    carpeta.mkdir(parents=True, exist_ok=True)

    df = cargar_registro()
    if df is None or df.empty:
        print(
            f"No hay registro con vocal real marcada en {cfg_diag.ARCHIVO_REGISTRO_WEBCAM}. "
            "Graba una sesión en la demo con G y las teclas de vocal."
        )
        return

    grafica_matriz_por_condicion(df, carpeta)
    tabla = tabla_aciertos(df, carpeta)
    print(tabla.to_string(index=False))
    grafica_probabilidades(df, carpeta)
