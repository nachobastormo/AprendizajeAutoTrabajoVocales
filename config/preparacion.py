"""Configuración de los DATOS DERIVADOS del dataset (src/preparacion/).

Las carpetas de `dataset_derivados/` no van a git: se regeneran con los scripts de
`src/preparacion/`. Los ficheros de `metadata/generados/` sí van a git, porque los repartos
y el banco de fondos guardan estas rutas.
"""

from config.captura import ARCHIVO_CSV, CARPETA_DATASET, VOCALES_VALIDAS  # noqa: F401

CARPETA_DERIVADOS = "dataset_derivados"
CARPETA_GENERADOS = "metadata/generados"

CARPETA_DATASET_SIN_FONDO = f"{CARPETA_DERIVADOS}/sin_fondo"        # mediapipe_dataset.py
CARPETA_MASCARAS = f"{CARPETA_DERIVADOS}/mascaras"                  # mediapipe_dataset.py
ARCHIVO_PUNTOS_MANO = f"{CARPETA_GENERADOS}/puntos_mano.csv"        # mediapipe_dataset.py
ARCHIVO_FALLOS_SIN_FONDO = f"{CARPETA_GENERADOS}/sin_fondo_fallos.csv"  # mediapipe_dataset.py
CARPETA_DATASET_GRIS_CLAHE = f"{CARPETA_DERIVADOS}/gris_clahe"      # gris_clahe.py
CARPETA_FONDOS = f"{CARPETA_DERIVADOS}/fondos"                      # fondos_dataset.py
ARCHIVO_FONDOS = f"{CARPETA_GENERADOS}/fondos.csv"                  # fondos_dataset.py
CARPETA_SPLITS = f"{CARPETA_GENERADOS}/splits"                      # entrenar.py
