"""Configuración del proyecto, dividida por fases.

- `config.captura`: cámara, MediaPipe, recorte de la mano y rutas del dataset.
- `config.preparacion`: rutas de los datos derivados y de `metadata/generados/`.
- `config.entrenamiento`: hiperparámetros de entrenamiento, augmentation y arquitecturas.
- `config.cnn_propia`: registro de las versiones de la CNN propia.
- `config.diagnostico`: salidas y parámetros de los scripts de diagnóstico.

Uso:
    from config import captura as cfg
    from config import entrenamiento as cfg
"""
