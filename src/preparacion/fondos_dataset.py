"""Crea el banco de fondos con el que se cambia el fondo de las fotos al entrenar.

- Fondos reales: fotos de Train (nunca de Val ni de Test) con la mano borrada por
  *inpainting* a partir de su máscara (`mediapipe_dataset.py`). Se reparten por
  igual entre sesiones, para que ninguna domine.
- Fondos sintéticos: colores lisos, degradados, manchas, rayas, formas y zonas muy
  claras como una ventana a contraluz.

Escribe `dataset_derivados/fondos/` y `metadata/generados/fondos.csv`.
    python src/preparacion/fondos_dataset.py --splits metadata/generados/splits/sesiones_gris_clahe.csv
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

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import preparacion as cfg  # noqa: E402

LADO = 224


def _fondo_real(ruta_imagen: Path, ruta_mascara: Path) -> np.ndarray:
    imagen = cv2.imread(str(ruta_imagen))
    mascara = cv2.imread(str(ruta_mascara), cv2.IMREAD_GRAYSCALE)
    # Se agranda la máscara para borrar también el halo de piel que deja alrededor.
    zona = cv2.dilate((mascara > 10).astype(np.uint8) * 255, np.ones((15, 15), np.uint8))
    return cv2.inpaint(imagen, zona, 9, cv2.INPAINT_TELEA)


def _color(rng) -> np.ndarray:
    return rng.integers(0, 256, 3).astype(np.float32)


def _fondo_sintetico(rng) -> np.ndarray:
    yy, xx = np.mgrid[0:LADO, 0:LADO].astype(np.float32) / (LADO - 1)
    tipo = rng.integers(6)
    if tipo == 0:
        fondo = np.ones((LADO, LADO, 3), np.float32) * _color(rng)
    elif tipo == 1:
        angulo = rng.uniform(0, 2 * np.pi)
        t = xx * np.cos(angulo) + yy * np.sin(angulo)
        t = (t - t.min()) / (t.max() - t.min())
        fondo = _color(rng) * (1 - t[..., None]) + _color(rng) * t[..., None]
    elif tipo == 2:
        celdas = int(rng.integers(3, 16))
        fondo = cv2.resize(rng.uniform(0, 255, (celdas, celdas, 3)).astype(np.float32), (LADO, LADO),
                           interpolation=cv2.INTER_CUBIC)
    elif tipo == 3:
        periodo = rng.uniform(6, 40)
        angulo = rng.choice([0, np.pi / 2, rng.uniform(0, np.pi)])
        t = (xx * np.cos(angulo) + yy * np.sin(angulo)) * LADO / periodo
        t = (np.sin(2 * np.pi * t) + 1) / 2
        fondo = _color(rng) * (1 - t[..., None]) + _color(rng) * t[..., None]
    elif tipo == 4:
        fondo = np.ones((LADO, LADO, 3), np.float32) * _color(rng)
        for _ in range(int(rng.integers(4, 15))):
            x1, y1 = rng.integers(-40, LADO, 2)
            ancho, alto = rng.integers(15, 140, 2)
            color = tuple(float(c) for c in _color(rng))
            if rng.random() < 0.5:
                cv2.rectangle(fondo, (int(x1), int(y1)), (int(x1 + ancho), int(y1 + alto)), color, -1)
            else:
                cv2.circle(fondo, (int(x1), int(y1)), int(ancho // 2), color, -1)
    else:
        claro = rng.uniform(200, 255)
        angulo = rng.uniform(0, 2 * np.pi)
        t = xx * np.cos(angulo) + yy * np.sin(angulo)
        t = (t - t.min()) / (t.max() - t.min())
        fondo = np.ones((LADO, LADO, 3), np.float32) * claro - t[..., None] * rng.uniform(0, 80)
        if rng.random() < 0.5:
            x = int(rng.integers(0, LADO))
            cv2.rectangle(fondo, (x, 0), (x + int(rng.integers(5, 30)), LADO), tuple(float(c) for c in _color(rng) * 0.4), -1)
    fondo = cv2.GaussianBlur(fondo, (0, 0), rng.uniform(0.5, 3.0))
    fondo += rng.normal(0, rng.uniform(0, 8), fondo.shape)
    return np.clip(fondo, 0, 255).astype(np.uint8)


def fondos_dataset(archivo_splits: str, reales: int, sinteticos: int, semilla: int) -> None:
    rng = np.random.default_rng(semilla)
    splits = pd.read_csv(archivo_splits)
    etiquetas = pd.read_csv(cfg.ARCHIVO_CSV)[["nombre_imagen", "sesion"]]
    train = splits[(splits["split"] == "train") & ~splits["es_flip"]].merge(etiquetas, on="nombre_imagen")

    por_sesion = max(1, reales // train["sesion"].nunique())
    elegidas = pd.concat(
        g.sample(min(len(g), por_sesion), random_state=semilla) for _, g in train.groupby("sesion")
    ).head(reales)

    destino = Path(cfg.CARPETA_FONDOS)
    destino.mkdir(parents=True, exist_ok=True)
    for viejo in destino.glob("*.jpg"):
        viejo.unlink()

    filas = []
    for i, fila in enumerate(elegidas.itertuples(index=False)):
        ruta_imagen = Path(cfg.CARPETA_DATASET) / fila.etiqueta / fila.nombre_imagen
        ruta_mascara = Path(cfg.CARPETA_MASCARAS) / fila.etiqueta / fila.nombre_imagen.replace(".jpg", ".png")
        nombre = f"real_{i:04d}.jpg"
        cv2.imwrite(str(destino / nombre), _fondo_real(ruta_imagen, ruta_mascara))
        filas.append((Path(cfg.CARPETA_FONDOS, nombre).as_posix(), "real", fila.sesion))
    for i in range(sinteticos):
        nombre = f"sintetico_{i:04d}.jpg"
        cv2.imwrite(str(destino / nombre), _fondo_sintetico(rng))
        filas.append((Path(cfg.CARPETA_FONDOS, nombre).as_posix(), "sintetico", ""))

    pd.DataFrame(filas, columns=["ruta_relativa", "tipo", "sesion"]).to_csv(cfg.ARCHIVO_FONDOS, index=False)
    print(f"Fondos: {len(elegidas)} reales de {elegidas['sesion'].nunique()} sesiones de Train "
          f"y {sinteticos} sintéticos en {destino}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", required=True, help="Split del que se toman las fotos de Train.")
    parser.add_argument("--reales", type=int, default=600)
    parser.add_argument("--sinteticos", type=int, default=400)
    parser.add_argument("--semilla", type=int, default=42)
    args = parser.parse_args()
    fondos_dataset(args.splits, args.reales, args.sinteticos, args.semilla)
