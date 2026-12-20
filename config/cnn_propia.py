"""Registro de las versiones de `cnn_propia`.

Cada versión nueva se añade aquí antes de entrenarla. `entrenar.py` no entrena una
versión que no tenga entrada, y copia estos valores en `metricas.json` para que cada
resultado sepa con qué datos, imagen y tamaño se obtuvo. Los hiperparámetros comunes
(épocas, learning rate, augmentation, arquitectura) están en `config/entrenamiento.py`;
los que tenía cada entrenamiento quedan en su `metricas.json`.

Hay una versión por cada fase del proceso (ver z_misc/PROCESO.txt).

Campos:
- `descripcion`: qué cambia respecto a la versión anterior y por qué.
- `persona_test`: persona que queda entera en Test (`None` si no).
- `sesiones_test` (opcional): sesiones que quedan enteras en Test.
- `archivo_splits`: fichero del reparto. Si existe se usa tal cual; si no, se genera.
- `excluir_sesiones` (opcional): sesiones que no se usan; se quitan antes de repartir. La v1
  y la v2 excluyen las sesiones capturadas después de entrenarlas, para que su reparto salga
  igual con el `metadata/capturas/etiquetas.csv` actual.
- `tamano`: lado de la imagen en píxeles con el que entra a la red.
- `imagen`: `original`, `sin_fondo` (`src/preparacion/mediapipe_dataset.py`) o `gris_clahe`
  (`src/preparacion/gris_clahe.py`). La demo aplica lo mismo a la webcam.
- `solo_con_mano` (opcional): quitar las fotos en las que MediaPipe no encontró la mano.
  Obligatorio con `sin_fondo`, porque esas fotos no existen en `dataset_derivados/sin_fondo/`.
- `excluir_fotos` (opcional): CSV con fotos mal etiquetadas que no se usan (ni sus espejos).
- `fondos_aleatorios` (opcional): probabilidad de cambiar el fondo de cada foto de Train por uno
  del banco (`src/preparacion/fondos_dataset.py`), usando la máscara de la mano.
- `epocas` (opcional): máximo de épocas; sin él, `EPOCAS` de `config/entrenamiento.py`.
"""

from config.preparacion import CARPETA_SPLITS

SESIONES_TEST = ["jose_20261129_162002", "luis_20261202_110552"]
SESIONES_LUISLUZ = [
    "luisluz_20261217_213746",
    "luisluz_20261217_215619",
    "luisluz_20261217_233454",
    "luisluz_20261218_091229",
]
# Sesiones de nacho del 18/12: no entran en ningún reparto y sirven de Test a ciegas
# (src/evaluacion/evaluar_sesiones.py).
SESIONES_EXTRA = ["nacho_20261218_150911", "nacho_20261218_151531"]
# Fotos mal etiquetadas (columna nombre_imagen, sin los _flip).
FOTOS_EXCLUIDAS = "metadata/capturas/fotos_excluidas.csv"

EXPERIMENTOS = {
    1: {
        "descripcion": (
            "Fotos repartidas al azar en Train, Val y Test (70/15/15), a 224 px. Da un 99.84% en Test, "
            "pero en la webcam falla A, E e I: la captura guarda una foto cada 0,35 s y casi todas las "
            "fotos de Test tienen una gemela en Train."
        ),
        "persona_test": None,
        "archivo_splits": f"{CARPETA_SPLITS}/aleatorio.csv",
        "excluir_sesiones": SESIONES_LUISLUZ + SESIONES_EXTRA,
        "tamano": 224,
        "imagen": "original",
        "epocas": 60,
    },
    2: {
        "descripcion": (
            "Todas las fotos de jaume en Test, para medir con una persona que el modelo no ha visto, "
            "y 128 px para que cada entrenamiento tarde unos 40 minutos y no 2-3 horas."
        ),
        "persona_test": "jaume",
        "archivo_splits": f"{CARPETA_SPLITS}/sin_jaume.csv",
        "excluir_sesiones": SESIONES_LUISLUZ + SESIONES_EXTRA,
        "tamano": 128,
        "imagen": "original",
        "epocas": 60,
    },
    3: {
        "descripcion": (
            "Test = dos sesiones completas (jose_162002 y luis_110552); Train y Val con el resto de "
            "sesiones, incluidas las de luisluz con luz frontal. Foto en color con su fondo."
        ),
        "persona_test": None,
        "sesiones_test": SESIONES_TEST,
        "archivo_splits": f"{CARPETA_SPLITS}/sesiones.csv",
        "excluir_sesiones": SESIONES_EXTRA,
        "tamano": 128,
        "imagen": "original",
        "epocas": 60,
    },
    4: {
        "descripcion": (
            "Como la v3 (mismo reparto) con el fondo quitado: todo lo que no es mano va a negro con una "
            "máscara hecha a partir de los puntos de MediaPipe. Solo cambia eso."
        ),
        "persona_test": None,
        "sesiones_test": SESIONES_TEST,
        "archivo_splits": f"{CARPETA_SPLITS}/sesiones_sin_fondo.csv",
        "excluir_sesiones": SESIONES_EXTRA,
        "tamano": 128,
        "imagen": "sin_fondo",
        "solo_con_mano": True,
        "epocas": 60,
    },
    5: {
        "descripcion": (
            "Foto original con su fondo, en gris y con el contraste ecualizado por zonas (CLAHE), sin "
            "MediaPipe al predecir salvo para el recorte. Al entrenar, la mitad de las fotos de Train "
            "llevan otro fondo del banco antes de CLAHE: en luisluz cada vocal se grabó en un sitio "
            "distinto y el fondo delataba la vocal. Mismo Test que la v3 y la v4, sin las fotos mal "
            "etiquetadas."
        ),
        "persona_test": None,
        "sesiones_test": SESIONES_TEST,
        "archivo_splits": f"{CARPETA_SPLITS}/sesiones_gris_clahe.csv",
        "excluir_sesiones": SESIONES_EXTRA,
        "excluir_fotos": FOTOS_EXCLUIDAS,
        "tamano": 128,
        "imagen": "gris_clahe",
        "solo_con_mano": True,
        "fondos_aleatorios": 0.5,
        "epocas": 60,
    },
}
