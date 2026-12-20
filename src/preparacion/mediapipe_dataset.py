"""Busca la mano con MediaPipe en cada foto del dataset y guarda lo que sale de ella.

Para cada foto original se buscan los 21 puntos (si no aparecen, se prueba con la foto
invertida). Su copia `_flip` usa los mismos puntos reflejados, así las dos llevan
exactamente la misma máscara. Se escriben:
- `metadata/generados/puntos_mano.csv`: x, y, z de cada punto en píxeles del recorte (red de puntos,
  `src/puntos_mediapipe/`). La z es la profundidad de MediaPipe, en la misma escala que x.
- `dataset_derivados/mascaras/<V>/<nombre>.png`: la máscara de `mascara_mano`, 0-255 (v5).
- `dataset_derivados/sin_fondo/<V>/<nombre>.jpg`: la foto con todo lo que no es mano en negro (v4).
- `metadata/generados/sin_fondo_fallos.csv`: originales en los que no se encontró la mano. No tienen
  nada de lo anterior y los repartos con `solo_con_mano` los dejan fuera.

Es incremental: solo procesa las fotos que aún no tengan todo hecho.
    python src/preparacion/mediapipe_dataset.py
    python src/preparacion/mediapipe_dataset.py --forzar   # rehacerlas todas
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import preparacion as cfg  # noqa: E402
from src.preparacion.mascara_mano import DetectorRecortes, mascara_mano, reflejar_puntos  # noqa: E402

COLUMNAS_PUNTOS = [f"{eje}{i}" for i in range(21) for eje in ("x", "y", "z")]


def _buscar_mano(detector: DetectorRecortes, imagen: np.ndarray) -> np.ndarray | None:
    """Puntos (21, 3) en píxeles, probando también con la foto invertida."""
    puntos = detector.detectar(imagen, con_z=True)
    if puntos is None:
        puntos_flip = detector.detectar(cv2.flip(imagen, 1), con_z=True)
        puntos = None if puntos_flip is None else reflejar_puntos(puntos_flip, imagen.shape[1])
    return puntos


def mediapipe_dataset(forzar: bool = False) -> None:
    df = pd.read_csv(RAIZ_PROYECTO / cfg.ARCHIVO_CSV)
    originales = df[~df["nombre_imagen"].str.contains("_flip", regex=False)]
    nombres = set(df["nombre_imagen"])
    origen = RAIZ_PROYECTO / cfg.CARPETA_DATASET
    carpeta_mascaras = RAIZ_PROYECTO / cfg.CARPETA_MASCARAS
    carpeta_sin_fondo = RAIZ_PROYECTO / cfg.CARPETA_DATASET_SIN_FONDO
    ruta_puntos = RAIZ_PROYECTO / cfg.ARCHIVO_PUNTOS_MANO
    ruta_fallos = RAIZ_PROYECTO / cfg.ARCHIVO_FALLOS_SIN_FONDO
    for carpeta in (carpeta_mascaras, carpeta_sin_fondo):
        for vocal in cfg.VOCALES_VALIDAS:
            (carpeta / vocal).mkdir(parents=True, exist_ok=True)

    puntos_guardados: dict[str, list[float]] = {}
    fallos: set[str] = set()
    if not forzar and ruta_puntos.exists():
        tabla = pd.read_csv(ruta_puntos)
        puntos_guardados = dict(zip(tabla["nombre_imagen"], tabla[COLUMNAS_PUNTOS].to_numpy().tolist()))
    if not forzar and ruta_fallos.exists():
        fallos = set(pd.read_csv(ruta_fallos)["nombre_imagen"])

    detector = DetectorRecortes()
    hechas = saltadas = 0
    t0 = time.perf_counter()
    try:
        for i, fila in enumerate(originales.itertuples(index=False), start=1):
            nombre_flip = fila.nombre_imagen.replace(".jpg", "_flip.jpg")
            copia = [fila.nombre_imagen] + ([nombre_flip] if nombre_flip in nombres else [])
            salidas = {
                n: (carpeta_mascaras / fila.etiqueta / n.replace(".jpg", ".png"), carpeta_sin_fondo / fila.etiqueta / n)
                for n in copia
            }
            hecha = all(n in puntos_guardados and m.exists() and s.exists() for n, (m, s) in salidas.items())
            if not forzar and (hecha or fila.nombre_imagen in fallos):
                saltadas += 1
                continue

            imagen = cv2.imread(str(origen / fila.etiqueta / fila.nombre_imagen))
            if imagen is None:
                raise FileNotFoundError(origen / fila.etiqueta / fila.nombre_imagen)
            puntos = _buscar_mano(detector, imagen)
            if puntos is None:
                fallos.add(fila.nombre_imagen)
                for n, rutas in salidas.items():
                    puntos_guardados.pop(n, None)
                    for ruta in rutas:
                        ruta.unlink(missing_ok=True)
                continue

            fallos.discard(fila.nombre_imagen)
            for n, (ruta_mascara, ruta_sin_fondo) in salidas.items():
                foto = imagen if n == fila.nombre_imagen else cv2.imread(str(origen / fila.etiqueta / n))
                p = puntos if n == fila.nombre_imagen else reflejar_puntos(puntos, imagen.shape[1])
                mascara = mascara_mano(foto.shape[0], foto.shape[1], p)
                puntos_guardados[n] = p.reshape(-1).tolist()
                cv2.imwrite(str(ruta_mascara), (mascara * 255).round().astype(np.uint8))
                cv2.imwrite(str(ruta_sin_fondo), (foto.astype(np.float32) * mascara[..., None]).astype(np.uint8))
            hechas += 1
            if i % 1000 == 0:
                print(f"  {i}/{len(originales)} originales ({time.perf_counter() - t0:.0f} s)", flush=True)
    finally:
        detector.cerrar()

    orden = [n for o in originales["nombre_imagen"] for n in (o, o.replace(".jpg", "_flip.jpg"))]
    filas = [[n, *puntos_guardados[n]] for n in orden if n in puntos_guardados]
    ruta_puntos.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas, columns=["nombre_imagen", *COLUMNAS_PUNTOS]).to_csv(ruta_puntos, index=False, float_format="%.3f")
    pd.DataFrame({"nombre_imagen": sorted(fallos)}).to_csv(ruta_fallos, index=False)

    print(f"Procesadas: {hechas} | Ya estaban: {saltadas} | Sin mano detectada: {len(fallos)}")
    if fallos:
        print("Fallos por persona:\n" + pd.Series([n.split("_")[1] for n in fallos]).value_counts().to_string())
    print(f"Puntos: {ruta_puntos} | Fallos: {ruta_fallos}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Puntos, máscaras y fotos sin fondo con MediaPipe.")
    parser.add_argument("--forzar", action="store_true", help="Rehacer todas las fotos.")
    mediapipe_dataset(forzar=parser.parse_args().forzar)
