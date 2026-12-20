"""Diagnóstico de los datos: balance, sesiones y brillo de las fotos.

Lee `metadata/capturas/etiquetas.csv` y las imágenes de `dataset/`. Sirve para comprobar si
la luz cambia entre vocales, personas y tandas, algo que el modelo puede usar como atajo.

Genera en `resultados/diagnostico/datos/`:
- `balance_persona_vocal.png` y `balance_persona_vocal.csv`
- `brillo_por_vocal.png` (brillo medio por vocal y tanda)
- `brillo_por_persona.png` (distribución de brillo por persona y tanda)
- `resumen_brillo.csv`
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import captura as cfg_captura  # noqa: E402
from config import diagnostico as cfg_diag  # noqa: E402
from src import graficas  # noqa: E402

from src.graficas import plt  # noqa: E402


def cargar_etiquetas() -> pd.DataFrame:
    df = pd.read_csv(RAIZ_PROYECTO / cfg_captura.ARCHIVO_CSV)
    df["es_flip"] = df["nombre_imagen"].str.contains("_flip", regex=False)
    df["numero"] = df["nombre_imagen"].str.extract(r"_(\d{4})")[0].astype(int)
    df["tanda"] = np.where(df["numero"] <= cfg_diag.UMBRAL_TANDA, "tanda 1", "tanda 2")
    return df


def medir_brillo(df: pd.DataFrame) -> pd.DataFrame:
    if cfg_diag.SOLO_ORIGINALES_BRILLO:
        df = df[~df["es_flip"]].copy()
    else:
        df = df.copy()

    medidas = []
    for fila in df.itertuples(index=False):
        ruta = RAIZ_PROYECTO / cfg_captura.CARPETA_DATASET / fila.etiqueta / fila.nombre_imagen
        pixeles = np.asarray(Image.open(ruta).convert("L"), dtype=np.float32)
        medidas.append((float(pixeles.mean()), float(pixeles.std())))

    df["brillo"] = [m[0] for m in medidas]
    df["contraste"] = [m[1] for m in medidas]
    return df


def grafica_balance(df: pd.DataFrame, carpeta: Path) -> None:
    tabla = pd.crosstab(df["usuario"], df["etiqueta"])
    tabla.to_csv(carpeta / "balance_persona_vocal.csv")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.heatmap(tabla, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title("Fotos por persona y vocal (dataset completo)")
    ax.set_xlabel("Vocal")
    ax.set_ylabel("Persona")
    graficas.guardar(fig, carpeta / "balance_persona_vocal.png")


def grafica_brillo_por_vocal(df: pd.DataFrame, carpeta: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df, x="etiqueta", y="brillo", hue="tanda", ax=ax)
    ax.set_title("Brillo medio de cada foto por vocal y tanda")
    ax.set_xlabel("Vocal")
    ax.set_ylabel("Brillo (0-255)")
    graficas.guardar(fig, carpeta / "brillo_por_vocal.png")


def grafica_brillo_por_persona(df: pd.DataFrame, carpeta: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df, x="usuario", y="brillo", hue="tanda", ax=ax)
    ax.set_title("Brillo medio de cada foto por persona y tanda")
    ax.set_xlabel("Persona")
    ax.set_ylabel("Brillo (0-255)")
    graficas.guardar(fig, carpeta / "brillo_por_persona.png")


def resumen_brillo(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["etiqueta", "tanda"])["brillo"]
        .agg(["mean", "std", "count"])
        .round(2)
        .reset_index()
    )


def ejecutar(carpeta_salida: Path) -> None:
    carpeta = carpeta_salida / "datos"
    carpeta.mkdir(parents=True, exist_ok=True)

    etiquetas = cargar_etiquetas()
    grafica_balance(etiquetas, carpeta)

    con_brillo = medir_brillo(etiquetas)
    grafica_brillo_por_vocal(con_brillo, carpeta)
    grafica_brillo_por_persona(con_brillo, carpeta)

    resumen = resumen_brillo(con_brillo)
    resumen.to_csv(carpeta / "resumen_brillo.csv", index=False)
    print(resumen.to_string(index=False))
