"""Configuración del ENTRENAMIENTO y la evaluación (src/entrenamiento/ y src/evaluacion/).

Todos los hiperparámetros del proyecto están aquí, para poder experimentar sin
tocar el código. Cambia un valor cada vez y compara en `resultados/evaluacion/`.
"""

# Datos que vienen de la captura y de la preparación (definen el dataset; no se cambian aquí)
from config.captura import ARCHIVO_CSV, CARPETA_DATASET, TAMANO_ROI, VOCALES_VALIDAS  # noqa: F401
from config.cnn_propia import FOTOS_EXCLUIDAS, SESIONES_EXTRA, SESIONES_TEST  # noqa: E402
from config.preparacion import (  # noqa: F401
    ARCHIVO_FALLOS_SIN_FONDO,
    ARCHIVO_FONDOS,
    ARCHIVO_PUNTOS_MANO,
    CARPETA_DATASET_GRIS_CLAHE,
    CARPETA_DATASET_SIN_FONDO,
    CARPETA_FONDOS,
    CARPETA_MASCARAS,
    CARPETA_SPLITS,
)

# =============================================================================
# 1. Rutas de salida
# =============================================================================
# Reparto al azar por fotos: el de cnn_propia v1 y el de mobilenetv2 y resnet50 v2
ARCHIVO_SPLITS = f"{CARPETA_SPLITS}/aleatorio.csv"
CARPETA_MODELOS = "modelos"
CARPETA_RESULTADOS = "resultados"
CARPETA_ENTRENAMIENTOS = "resultados/entrenamiento"  # una carpeta por versión entrenada
CARPETA_EVALUACION = "resultados/evaluacion"         # comparativa/ y sesiones/

# =============================================================================
# 2. División del dataset y reproducibilidad
# =============================================================================
SEMILLA_ALEATORIA = 42
PROPORCION_TRAIN = 0.70
PROPORCION_VAL = 0.15
PROPORCION_TEST = 0.15

# Tamaño al que se redimensionan las fotos antes de entrar al modelo.
# Para experimentar rápido se puede bajar a (128, 128); hay que reentrenar
# después, porque la demo usa este mismo tamaño.
TAMANO_IMAGEN = (TAMANO_ROI, TAMANO_ROI)  # (224, 224)

# =============================================================================
# 3. Bucle de entrenamiento (común a los 3 modelos para una comparativa justa)
# =============================================================================
# mobilenetv2_v2 y resnet50_v2 se entrenaron con valores anteriores (30 épocas, LR 1e-3,
# patience 6 y 3 y augmentation más suave).
EPOCAS = 60                  # Máximo de épocas (EarlyStopping puede parar antes).
BATCH_SIZE = 32              # Imágenes que ve el modelo antes de cada actualización de pesos
LEARNING_RATE = 5e-4         # Tamaño del paso de Adam al ajustar los pesos.
USAR_CLASS_WEIGHT = True     # Compensa clases con más imágenes (E tiene 200 más)

# Métrica que vigilan EarlyStopping, ModelCheckpoint y ReduceLROnPlateau
METRICA_MONITORIZADA = "val_loss"

# EarlyStopping: para si la métrica no mejora en N épocas seguidas
PATIENCE_EARLY_STOPPING = 10

# ReduceLROnPlateau: multiplica el learning rate por FACTOR si no mejora en N épocas
PATIENCE_REDUCE_LR = 4
FACTOR_REDUCE_LR = 0.5
MIN_LEARNING_RATE = 1e-6

# =============================================================================
# 4. Data augmentation (cambios aleatorios a las fotos de train en cada época)
# =============================================================================
USAR_DATA_AUGMENTATION = True
AUG_ROTACION = 0.10      # Fracción de vuelta: 0.10 * 360° = ±36°.
AUG_ZOOM = 0.15          # Acercar/alejar hasta ±15%.
AUG_TRASLACION = 0.08    # Desplazar hasta un 8% en vertical y horizontal.
AUG_BRILLO = 0.30        # Más clara/oscura hasta ±30%.
AUG_CONTRASTE = 0.30     # Contraste multiplicado por un valor entre 0.7 y 1.3.

# =============================================================================
# 5. Arquitectura de la CNN propia (cnn_propia)
# =============================================================================
# Bloques convolucionales en orden. Cada tupla es:
#   (nº de filtros, nº de capas Conv2D seguidas, SpatialDropout2D al final del bloque)
# Un SpatialDropout de 0.0 significa que el bloque no lleva dropout.
CNN_BLOQUES = [
    (32, 1, 0.0),     # Bloque 1: bordes y texturas básicas
    (64, 1, 0.0),     # Bloque 2: contornos y dedos
    (128, 2, 0.15),   # Bloque 3: patrones de postura de la mano
    (256, 2, 0.15),   # Bloque 4: detalles finos (el meñique entre A e I)
]
CNN_TAMANO_KERNEL = 3          # Filtros de 3x3 píxeles
CNN_TAMANO_POOL = 2            # MaxPooling 2x2 (reduce la imagen a la mitad)
CNN_REGULARIZACION_L2 = 1e-4   # Penalización a los pesos grandes (contra el overfitting)
CNN_UNIDADES_DENSA = 128       # Neuronas de la capa densa antes de la salida
CNN_DROPOUT_DENSA = 0.4        # Fracción de neuronas que se apagan al azar en cada paso

# =============================================================================
# 6. Transfer learning (mobilenetv2 y resnet50)
# =============================================================================
TL_PESOS = "imagenet"          # Pesos preentrenados de partida
TL_ENTRENAR_BASE = False       # False = base congelada, solo se entrena la cabecera
TL_DROPOUT_CABECERA = 0.3      # Dropout antes de la capa de salida

# Versiones de mobilenetv2 y resnet50, iguales para los dos. Mismos campos que
# EXPERIMENTOS en config/cnn_propia.py.
VERSIONES_TL = {
    2: {
        "descripcion": (
            "Reparto al azar por fotos, el de cnn_propia v1, con los hiperparámetros anteriores. "
            "Dio 99.02% (mobilenetv2) y 99.84% (resnet50); no se guardan sus modelos ni resultados."
        ),
        "persona_test": None,
        "archivo_splits": ARCHIVO_SPLITS,
        "tamano": 224,
        "imagen": "original",
    },
    3: {
        "descripcion": (
            "Para compararlos con cnn_propia v5: mismas fotos y reparto (este fichero apunta a la foto "
            "en color), mismos hiperparámetros y la "
            "mitad de las fotos de Train con otro fondo del banco. La foto va en color y no en gris "
            "con CLAHE, porque los pesos de ImageNet se aprendieron en color."
        ),
        "persona_test": None,
        "sesiones_test": SESIONES_TEST,
        "archivo_splits": f"{CARPETA_SPLITS}/sesiones_preentrenados.csv",
        "excluir_sesiones": SESIONES_EXTRA,
        "excluir_fotos": FOTOS_EXCLUIDAS,
        "tamano": 224,
        "imagen": "original",
        "solo_con_mano": True,
        "fondos_aleatorios": 0.5,
        "epocas": 60,
    },
}
