"""Figura del informe: matrices de confusión en la sesión de luis de los tres modelos comparados.

Lee `resultados/evaluacion/sesiones/matrices_luis.csv` (generado por `evaluar_sesiones.py`) y
guarda `resultados/evaluacion/comparativa/matrices_luis.png`, la Figura 1 de `z_misc/informe.pdf`.

Uso:
    python src/evaluacion/figura_informe.py
"""

import sys
from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

import pandas as pd  # noqa: E402

from config import entrenamiento as cfg  # noqa: E402
from src import graficas  # noqa: E402
from src.graficas import plt  # noqa: E402

MODELOS = {"v5": "CNN propia v5", "mobilenetv2 v3": "MobileNetV2", "resnet50 v3": "ResNet50"}
ENTRADA = RAIZ_PROYECTO / cfg.CARPETA_EVALUACION / "sesiones" / "matrices_luis.csv"
SALIDA = RAIZ_PROYECTO / cfg.CARPETA_EVALUACION / "comparativa" / "matrices_luis.png"


def main() -> None:
    matrices = pd.read_csv(ENTRADA, index_col="real")
    fig, ejes = plt.subplots(1, len(MODELOS), figsize=(7.8, 2.4))
    for ax, (version, titulo) in zip(ejes, MODELOS.items()):
        m = matrices[matrices["version"] == version].drop(columns="version")
        acierto = m.to_numpy().trace() / m.to_numpy().sum() * 100
        graficas.matriz_confusion(ax, m.to_numpy(), list(m.columns), f"{titulo} ({acierto:.1f}%)")
    graficas.guardar(fig, SALIDA)
    print(f"Guardada en {SALIDA}")


if __name__ == "__main__":
    main()
