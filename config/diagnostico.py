"""Configuración del diagnóstico de fallos (src/diagnostico/).

Las gráficas leen el dataset, los modelos entrenados y el registro de la webcam.
Escriben solo en `resultados/diagnostico/` y no modifican ninguna versión de modelo.
"""

CARPETA_SALIDA = "resultados/diagnostico"
ARCHIVO_REGISTRO_WEBCAM = "resultados/diagnostico/webcam/registro_webcam.csv"

MODELO_ANALIZADO = "cnn_propia"

# Fotos numeradas 0001..UMBRAL_TANDA son la tanda 1 y el resto la tanda 2 (protocolo del README)
UMBRAL_TANDA = 100
SOLO_ORIGINALES_BRILLO = True

MAX_EJEMPLOS_GRADCAM = 8
PERPLEXITY_TSNE = 30

# Condiciones de luz que se marcan con la tecla L en la demo
CONDICIONES_LUZ = ["poca_luz", "frontal"]
