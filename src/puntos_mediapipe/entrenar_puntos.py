"""Prueba sin CNN: clasificar la vocal solo con los 21 puntos de MediaPipe y una red densa.

Sirve de referencia para la CNN: mide cuánto se acierta con la forma de la mano sola, sin
luz, piel ni fondo. Los puntos salen de `metadata/generados/puntos_mano.csv`
(`src/preparacion/mediapipe_dataset.py`); cada uno se pone relativo a la muñeca y se
divide por el tamaño de la mano. Red: 63 -> 256 -> 128 -> 5 con Dropout 0.3, 40 épocas.
En Train se añaden 5 copias de cada mano giradas hasta ±14°, escaladas un ±10% y con ruido.

Modos:
- por defecto: el reparto de cnn_propia v5 (mismo Train y mismo Test), midiendo las dos
  sesiones de Test y las sesiones de nacho del 18/12, con `--semillas` entrenamientos.
- `--persona-fuera`: cada persona entera fuera (luisluz cuenta como luis), entrenando con
  todas las fotos del resto.

Escribe `resultados/puntos_mediapipe/sesiones.csv` o `persona_fuera.csv`.

Uso desde la raíz del proyecto (con `.venv` activado):
    python src/puntos_mediapipe/entrenar_puntos.py --semillas 10
    python src/puntos_mediapipe/entrenar_puntos.py --persona-fuera --semillas 3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

import keras  # noqa: E402

from config import cnn_propia as cfg_cnn  # noqa: E402
from config import entrenamiento as cfg  # noqa: E402
from src.entrenamiento.data_pipeline import leer_etiquetas  # noqa: E402

VOCALES = list(cfg.VOCALES_VALIDAS)
ARCHIVO_SPLITS = cfg_cnn.EXPERIMENTOS[5]["archivo_splits"]
CARPETA_SALIDA = RAIZ_PROYECTO / cfg.CARPETA_RESULTADOS / "puntos_mediapipe"


def caracteristicas(puntos: np.ndarray, alinear: bool) -> np.ndarray:
    """(N, 21, 3) en píxeles -> (N, 63) relativos a la muñeca y escalados al tamaño de la mano."""
    p = puntos - puntos[:, :1, :]
    largo = np.linalg.norm(p[:, 9, :2], axis=1)
    ancho = np.linalg.norm(p[:, 5, :2] - p[:, 17, :2], axis=1)
    p = p / np.maximum(largo, 1.2 * ancho)[:, None, None]
    if alinear:
        angulo = np.arctan2(p[:, 9, 0], -p[:, 9, 1])
        coseno, seno = np.cos(-angulo)[:, None], np.sin(-angulo)[:, None]
        x, y = p[:, :, 0].copy(), p[:, :, 1].copy()
        p[:, :, 0] = coseno * x - seno * y
        p[:, :, 1] = seno * x + coseno * y
    return p.reshape(len(p), -1).astype(np.float32)


def aumentar(puntos: np.ndarray, rng: np.random.Generator, copias: int = 5) -> np.ndarray:
    salida = [puntos]
    for _ in range(copias):
        angulo = rng.uniform(-0.25, 0.25, len(puntos))
        escala = rng.uniform(0.9, 1.1, len(puntos))
        coseno, seno = np.cos(angulo)[:, None], np.sin(angulo)[:, None]
        q = puntos - puntos[:, :1, :]
        x, y = q[:, :, 0].copy(), q[:, :, 1].copy()
        q[:, :, 0] = coseno * x - seno * y
        q[:, :, 1] = seno * x + coseno * y
        q = q * escala[:, None, None]
        tamano = np.linalg.norm(q[:, 9, :2], axis=1)[:, None, None]
        salida.append(q + rng.normal(0, 0.03, q.shape) * tamano)
    return np.concatenate(salida)


def cargar_datos() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Fotos con puntos, sin las mal etiquetadas; `split` es el de la v5 o `extra`."""
    etiquetas = leer_etiquetas()
    tabla_puntos = pd.read_csv(RAIZ_PROYECTO / cfg.ARCHIVO_PUNTOS_MANO).set_index("nombre_imagen")

    df = etiquetas[etiquetas["nombre_imagen"].isin(tabla_puntos.index) & ~etiquetas["excluida"]]
    split = pd.read_csv(RAIZ_PROYECTO / ARCHIVO_SPLITS)[["nombre_imagen", "split"]]
    df = df.merge(split, on="nombre_imagen", how="left")
    df.loc[df["sesion_base"].isin(cfg_cnn.SESIONES_EXTRA), "split"] = "extra"
    df = df[df["split"].notna()].reset_index(drop=True)

    puntos = tabla_puntos.loc[df["nombre_imagen"]].to_numpy(np.float32).reshape(-1, 21, 3)
    y = df["etiqueta"].map({v: i for i, v in enumerate(VOCALES)}).to_numpy()
    return df, puntos, y


def entrenar_red(puntos: np.ndarray, y: np.ndarray, semilla: int, alinear: bool) -> keras.Model:
    keras.utils.set_random_seed(semilla)
    rng = np.random.default_rng(semilla)
    aumentados = aumentar(puntos, rng)
    modelo = keras.Sequential([
        keras.layers.Input((63,)),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(len(VOCALES), activation="softmax"),
    ])
    modelo.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    modelo.fit(
        caracteristicas(aumentados, alinear),
        np.tile(y, len(aumentados) // len(y)),
        epochs=40,
        batch_size=128,
        verbose=0,
    )
    return modelo


def resumen(grupo: str, aciertos: list[float], por_vocal: list[list[float]]) -> dict:
    a = np.array(aciertos)
    fila = {"grupo": grupo, "media": a.mean(), "desv": a.std(), "min": a.min(), "max": a.max()}
    fila.update({f"vocal_{v}": x for v, x in zip(VOCALES, np.mean(por_vocal, axis=0))})
    return fila


def modo_sesiones(df, puntos, y, semillas: int, alinear: bool) -> pd.DataFrame:
    jose, luis = cfg_cnn.SESIONES_TEST
    grupos = {
        luis: df["sesion_base"] == luis,
        jose: df["sesion_base"] == jose,
        "extra (nacho 18/12)": df["split"] == "extra",
    }
    entreno = (df["split"] == "train").to_numpy()
    aciertos = {g: [] for g in grupos}
    por_vocal = {g: [] for g in grupos}
    for semilla in range(semillas):
        modelo = entrenar_red(puntos[entreno], y[entreno], semilla, alinear)
        pred = modelo.predict(caracteristicas(puntos, alinear), verbose=0).argmax(1)
        for g, m in grupos.items():
            m = m.to_numpy()
            aciertos[g].append((pred[m] == y[m]).mean() * 100)
            por_vocal[g].append([(pred[m & (y == k)] == k).mean() * 100 for k in range(len(VOCALES))])
        print(f"  semilla {semilla}: " + ", ".join(f"{g} {aciertos[g][-1]:.1f}%" for g in grupos), flush=True)
    return pd.DataFrame([resumen(g, aciertos[g], por_vocal[g]) for g in grupos])


def modo_persona_fuera(df, puntos, y, semillas: int, alinear: bool) -> pd.DataFrame:
    persona = df["usuario"].replace({"luisluz": "luis"})
    filas = []
    for fuera in sorted(persona.unique()):
        entreno = (persona != fuera).to_numpy()
        aciertos, por_vocal = [], []
        for semilla in range(semillas):
            modelo = entrenar_red(puntos[entreno], y[entreno], semilla, alinear)
            pred = modelo.predict(caracteristicas(puntos[~entreno], alinear), verbose=0).argmax(1)
            yt = y[~entreno]
            aciertos.append((pred == yt).mean() * 100)
            por_vocal.append([(pred[yt == k] == k).mean() * 100 for k in range(len(VOCALES))])
        filas.append(resumen(f"{fuera} fuera ({int((~entreno).sum())} fotos)", aciertos, por_vocal))
        print(f"  {filas[-1]['grupo']}: {filas[-1]['media']:.1f}%", flush=True)
    return pd.DataFrame(filas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Red densa con los 21 puntos de MediaPipe (sin CNN).")
    parser.add_argument("--semillas", type=int, default=10, help="Entrenamientos con semillas 0..N-1.")
    parser.add_argument("--persona-fuera", action="store_true", help="Deja cada persona entera fuera.")
    parser.add_argument("--alinear", action="store_true",
                        help="Gira cada mano para que muñeca -> nudillo del corazón apunte hacia arriba.")
    args = parser.parse_args()

    df, puntos, y = cargar_datos()
    print(df.groupby(["split", "usuario"]).size().unstack(fill_value=0))
    inicio = time.perf_counter()
    if args.persona_fuera:
        tabla, nombre = modo_persona_fuera(df, puntos, y, args.semillas, args.alinear), "persona_fuera.csv"
    else:
        tabla, nombre = modo_sesiones(df, puntos, y, args.semillas, args.alinear), "sesiones.csv"
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    tabla = tabla.round(2)
    tabla.to_csv(CARPETA_SALIDA / nombre, index=False)
    print(f"\n{args.semillas} semillas en {time.perf_counter() - inicio:.0f} s")
    print(tabla.to_string(index=False))
    print(f"Guardado en {CARPETA_SALIDA / nombre}")


if __name__ == "__main__":
    main()
