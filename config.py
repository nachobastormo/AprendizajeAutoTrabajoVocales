# Configuración general del sistema de captura LSE

# 1. Identificador del miembro del grupo (cambiar en cada portátil para no pisar fotos en GitHub)
USUARIO = "nacho"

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
TAMANO_ROI = 224          # Tamaño cuadrado final (224x224 píxeles) ideal para entrenar la CNN
MARGEN_ROI_PIXELES = 35   # Margen alrededor de los dedos para que no salgan cortados

# 5. Parámetros de captura inteligente
INTERVALO_MINIMO_SEGUNDOS = 0.35  # Tiempo mínimo entre una foto y la siguiente
MAX_IMAGENES_POR_VOCAL = 100      # Límite de capturas por tanda para una vocal
UMBRAL_MOVIMIENTO_MANO = 0.012    # Diferencia mínima en los puntos para no guardar fotos idénticas

# 6. Vocales permitidas y rutas relativas
VOCALES_VALIDAS = ["A", "E", "I", "O", "U"]
CARPETA_DATASET = "dataset2"
CARPETA_VIDEOS = "videos"
ARCHIVO_CSV = "metadata/etiquetas_v2.csv"

# 7. Parámetros del pipeline de entrenamiento y división del dataset
ARCHIVO_SPLITS = "metadata/splits.csv"
CARPETA_MODELOS = "modelos"
CARPETA_RESULTADOS = "resultados"
SEMILLA_ALEATORIA = 42
PROPORCION_TRAIN = 0.70
PROPORCION_VAL = 0.15
PROPORCION_TEST = 0.15
TAMANO_IMAGEN = (TAMANO_ROI, TAMANO_ROI)  # (224, 224)
BATCH_SIZE = 32

# 8. Hiperparámetros comunes de entrenamiento (comparativa justa entre los 3 modelos)
EPOCAS = 30
LEARNING_RATE = 1e-3
PATIENCE_EARLY_STOPPING = 6
PATIENCE_REDUCE_LR = 3
FACTOR_REDUCE_LR = 0.5
MIN_LEARNING_RATE = 1e-6
USAR_DATA_AUGMENTATION = True
USAR_CLASS_WEIGHT = True
