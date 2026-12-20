"""Registro por fotograma de la demo en directo, para analizar fallos con `analisis_webcam.py`.

Controles en la demo:
    `G` -> empezar o parar una sesión de registro
    `A`, `E`, `I`, `O`, `U` -> marcar la vocal que se está haciendo (vocal real)
    `L` -> cambiar la condición de luz marcada (ver `CONDICIONES_LUZ` en config/diagnostico.py)

Cada fila guarda las probabilidades suavizadas de la demo en ese momento.
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

import numpy as np  # noqa: E402

from config import diagnostico as cfg_diag  # noqa: E402
from config import entrenamiento as cfg  # noqa: E402

COLUMNAS = [
    "sesion",
    "marca_tiempo",
    "modelo",
    "version",
    "condicion_luz",
    "vocal_real",
    "vocal_predicha",
    "confianza",
    *[f"p_{vocal}" for vocal in cfg.VOCALES_VALIDAS],
]


class RegistroWebcam:
    def __init__(self) -> None:
        self.ruta = RAIZ_PROYECTO / cfg_diag.ARCHIVO_REGISTRO_WEBCAM
        self.vocal_real = ""
        self.condicion_luz = cfg_diag.CONDICIONES_LUZ[0]
        self._sesion: str | None = None
        self._archivo = None
        self._escritor = None

    @property
    def activo(self) -> bool:
        return self._archivo is not None

    def alternar(self) -> str:
        if self.activo:
            self.cerrar()
            return "Registro parado."
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        nuevo = not self.ruta.exists()
        self._sesion = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._archivo = open(self.ruta, "a", newline="", encoding="utf-8")
        self._escritor = csv.writer(self._archivo)
        if nuevo:
            self._escritor.writerow(COLUMNAS)
        return f"Registro iniciado en {self.ruta.name} (sesión {self._sesion})."

    def marcar_vocal(self, vocal: str) -> str:
        self.vocal_real = vocal
        return f"Vocal real marcada: {vocal}"

    def ciclar_luz(self) -> str:
        opciones = cfg_diag.CONDICIONES_LUZ
        indice = (opciones.index(self.condicion_luz) + 1) % len(opciones)
        self.condicion_luz = opciones[indice]
        return f"Condición de luz: {self.condicion_luz}"

    def registrar(self, probs: np.ndarray, clave_modelo: str, version: int) -> None:
        if not self.activo:
            return
        idx = int(np.argmax(probs))
        fila = [
            self._sesion,
            datetime.now().isoformat(timespec="milliseconds"),
            clave_modelo,
            version,
            self.condicion_luz,
            self.vocal_real,
            cfg.VOCALES_VALIDAS[idx],
            f"{float(probs[idx]):.4f}",
            *[f"{float(p):.4f}" for p in probs],
        ]
        self._escritor.writerow(fila)
        self._archivo.flush()

    def cerrar(self) -> None:
        if self._archivo is not None:
            self._archivo.close()
        self._archivo = None
        self._escritor = None
