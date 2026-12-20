"""Configuración de la CAPTURA del dataset LSE (main.py y src/captura/).

Aquí va todo lo relacionado con la toma de fotos: cámara, MediaPipe, recorte de
la mano y rutas del dataset. Las rutas de los datos derivados están en
`config/preparacion.py` y los hiperparámetros de entrenamiento en `config/entrenamiento.py`.
"""

# 1. Identificador del miembro del grupo (cambiar en cada portátil para no pisar fotos en GitHub)
USUARIO = "luisluz"

# 2. Parámetros de la cámara
INDICE_CAMARA = 0
ANCHO_CAMARA = 640
ALTO_CAMARA = 480
FPS_VIDEO = 20.0

# 3. Parámetros de detección de MediaPipe Hands
MAX_MANOS = 1
CONFIANZA_DETECCION = 0.7
CONFIANZA_SEGUIMIENTO = 0.7

# 4. Parámetros del recorte de la mano (ROI) para la CNN
USAR_ROI = True
TAMANO_ROI = 224          # Tamaño cuadrado final (224x224 píxeles) con el que se guardan las fotos
MARGEN_ROI_PIXELES = 35   # Margen alrededor de los dedos para que no salgan cortados

# 5. Parámetros de captura inteligente
INTERVALO_MINIMO_SEGUNDOS = 0.35  # Tiempo mínimo entre una foto y la siguiente
MAX_IMAGENES_POR_VOCAL = 100      # Límite de capturas por tanda para una vocal
UMBRAL_MOVIMIENTO_MANO = 0.012    # Diferencia mínima en los puntos para no guardar fotos idénticas

# 6. Vocales permitidas y rutas del dataset
VOCALES_VALIDAS = ["A", "E", "I", "O", "U"]
CARPETA_DATASET = "dataset"
CARPETA_VIDEOS = "videos"
ARCHIVO_CSV = "metadata/capturas/etiquetas.csv"
