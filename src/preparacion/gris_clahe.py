"""Escala de grises con contraste ecualizado por zonas (CLAHE).

`gris_clahe` la usan el entrenamiento de la v5 (Train compuesto), la demo (webcam en
directo) y este script, que crea `dataset_derivados/gris_clahe/`, para que el modelo vea
lo mismo al entrenar y al predecir.

Como script es incremental: solo procesa las fotos que aún no estén en la carpeta.
    python src/preparacion/gris_clahe.py
    python src/preparacion/gris_clahe.py --forzar   # rehacerlas todas
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import preparacion as cfg  # noqa: E402

# Las fotos del dataset miden 224 px: con 8x8 zonas cada una cubre 28 px. La demo
# redimensiona el recorte a este mismo lado antes, para que las zonas coincidan.
LADO = 224
LIMITE_CONTRASTE = 3.0
ZONAS = 8

# Un objeto CLAHE por hilo: guarda buffers internos y tf.data lo llama desde varios hilos.
_por_hilo = threading.local()


def gris_clahe(imagen_bgr: np.ndarray) -> np.ndarray:
    """Imagen BGR de `LADO`x`LADO` con los tres canales iguales (gris ecualizado)."""
    if not hasattr(_por_hilo, "clahe"):
        _por_hilo.clahe = cv2.createCLAHE(clipLimit=LIMITE_CONTRASTE, tileGridSize=(ZONAS, ZONAS))
    if imagen_bgr.shape[:2] != (LADO, LADO):
        imagen_bgr = cv2.resize(imagen_bgr, (LADO, LADO), interpolation=cv2.INTER_LINEAR)
    gris = _por_hilo.clahe.apply(cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY))
    return cv2.merge([gris, gris, gris])


def gris_clahe_dataset(forzar: bool = False) -> None:
    """Escribe `dataset_derivados/gris_clahe/<vocal>/<foto>` para cada foto de `etiquetas.csv`."""
    df = pd.read_csv(RAIZ_PROYECTO / cfg.ARCHIVO_CSV)
    origen = RAIZ_PROYECTO / cfg.CARPETA_DATASET
    destino = RAIZ_PROYECTO / cfg.CARPETA_DATASET_GRIS_CLAHE
    for vocal in cfg.VOCALES_VALIDAS:
        (destino / vocal).mkdir(parents=True, exist_ok=True)

    hechas = saltadas = 0
    t0 = time.perf_counter()
    for i, fila in enumerate(df.itertuples(index=False), start=1):
        salida = destino / fila.etiqueta / fila.nombre_imagen
        if salida.exists() and not forzar:
            saltadas += 1
            continue
        imagen = cv2.imread(str(origen / fila.etiqueta / fila.nombre_imagen))
        if imagen is None:
            raise FileNotFoundError(origen / fila.etiqueta / fila.nombre_imagen)
        cv2.imwrite(str(salida), gris_clahe(imagen))
        hechas += 1
        if i % 2000 == 0:
            print(f"  {i}/{len(df)} fotos ({time.perf_counter() - t0:.0f} s)")

    print(f"Procesadas: {hechas} | Ya estaban: {saltadas} | Carpeta: {destino}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crea dataset_derivados/gris_clahe/.")
    parser.add_argument("--forzar", action="store_true", help="Rehacer todas las fotos.")
    gris_clahe_dataset(forzar=parser.parse_args().forzar)
