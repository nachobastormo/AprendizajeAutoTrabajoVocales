"""Definición de las 3 arquitecturas CNN en Keras para reconocimiento de vocales LSE.

Modelos implementados:
1. `cnn_propia`: CNN diseñada desde cero con `keras.Sequential` (estilo mini-VGG).
2. `mobilenetv2`: Transfer Learning con `keras.applications.MobileNetV2` (pesos ImageNet).
3. `resnet50`: Transfer Learning con `keras.applications.ResNet50` (pesos ImageNet).

Todos los modelos se compilan bajo las mismas condiciones base (`Adam`,
`SparseCategoricalCrossentropy`, métrica `accuracy`) para garantizar una
comparativa justa en la memoria del proyecto.
"""

from __future__ import annotations

import sys
from pathlib import Path

import keras
from keras import applications, layers, regularizers

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

import config  # noqa: E402

MODELOS_DISPONIBLES = ("cnn_propia", "mobilenetv2", "resnet50")


def construir_cnn_propia(
    input_shape: tuple[int, int, int] = (*config.TAMANO_IMAGEN, 3),
    num_clases: int = len(config.VOCALES_VALIDAS),
) -> keras.Model:
    """Modelo 1: CNN propia desde cero (`Sequential`, estilo mini-VGG mejorada).

    Estructura:
    - 4 bloques convolucionales con filtros crecientes (32 -> 64 -> 128x2 -> 256x2),
      regularización L2 suave (`1e-4`), `BatchNormalization`, `ReLU` y `MaxPooling2D(2, 2)`.
    - `SpatialDropout2D(0.15)` en los bloques profundos (3 y 4) para reducir dependencia
      a patrones locales de iluminación/fondo y mejorar la generalización en webcam.
    - `GlobalAveragePooling2D` + `Dense(128, relu)` + `Dropout(0.4)` + `Dense(5, softmax)`.
    """
    reg_l2 = regularizers.l2(1e-4)
    modelo = keras.Sequential(
        [
            keras.Input(shape=input_shape, name="imagen_entrada"),
            # Bloque 1: bordes y texturas básicas
            layers.Conv2D(32, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg_l2),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            # Bloque 2: contornos y dedos
            layers.Conv2D(64, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg_l2),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            # Bloque 3 (doble Conv2D): patrones de postura de la mano
            layers.Conv2D(128, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg_l2),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(128, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg_l2),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.SpatialDropout2D(0.15),
            # Bloque 4 (doble Conv2D): características de alto nivel (diferencias finas A/E/O)
            layers.Conv2D(256, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg_l2),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(256, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg_l2),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.SpatialDropout2D(0.15),
            # Clasificador final
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu", kernel_regularizer=reg_l2),
            layers.Dropout(0.4),
            layers.Dense(num_clases, activation="softmax", name="salida_vocales"),
        ],
        name="cnn_propia",
    )
    return modelo


def construir_mobilenetv2(
    input_shape: tuple[int, int, int] = (*config.TAMANO_IMAGEN, 3),
    num_clases: int = len(config.VOCALES_VALIDAS),
    entrenar_base: bool = False,
) -> keras.Model:
    """Modelo 2: Transfer Learning con `MobileNetV2` (pesos `imagenet`).

    Por defecto usa estrategia de *Feature Extraction* (`entrenar_base=False`):
    la base preentrenada permanece congelada (con `BatchNormalization` en modo
    inferencia) y se entrena únicamente la cabecera de clasificación de 5 vocales.
    """
    entradas = keras.Input(shape=input_shape, name="imagen_entrada")
    base = applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base.trainable = entrenar_base

    x = base(entradas, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout_cabecera")(x)
    salidas = layers.Dense(num_clases, activation="softmax", name="salida_vocales")(x)

    return keras.Model(inputs=entradas, outputs=salidas, name="mobilenetv2")


def construir_resnet50(
    input_shape: tuple[int, int, int] = (*config.TAMANO_IMAGEN, 3),
    num_clases: int = len(config.VOCALES_VALIDAS),
    entrenar_base: bool = False,
) -> keras.Model:
    """Modelo 3: Transfer Learning con `ResNet50` (pesos `imagenet`).

    Por defecto usa estrategia de *Feature Extraction* (`entrenar_base=False`),
    con idéntica cabecera de clasificación que `MobileNetV2` para que la
    comparativa entre ambas arquitecturas preentrenadas sea directa y justa.
    """
    entradas = keras.Input(shape=input_shape, name="imagen_entrada")
    base = applications.ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base.trainable = entrenar_base

    x = base(entradas, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout_cabecera")(x)
    salidas = layers.Dense(num_clases, activation="softmax", name="salida_vocales")(x)

    return keras.Model(inputs=entradas, outputs=salidas, name="resnet50")


def construir_modelo(
    nombre: str,
    input_shape: tuple[int, int, int] = (*config.TAMANO_IMAGEN, 3),
    num_clases: int = len(config.VOCALES_VALIDAS),
    entrenar_base: bool = False,
) -> keras.Model:
    """Fábrica común para instanciar cualquiera de los 3 modelos por nombre."""
    nombre = nombre.lower().strip()
    if nombre == "cnn_propia":
        return construir_cnn_propia(input_shape=input_shape, num_clases=num_clases)
    if nombre == "mobilenetv2":
        return construir_mobilenetv2(
            input_shape=input_shape, num_clases=num_clases, entrenar_base=entrenar_base
        )
    if nombre == "resnet50":
        return construir_resnet50(
            input_shape=input_shape, num_clases=num_clases, entrenar_base=entrenar_base
        )
    raise ValueError(f"Modelo '{nombre}' no reconocido. Opciones: {MODELOS_DISPONIBLES}")


def compilar_modelo(
    modelo: keras.Model,
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """Compila el modelo con optimizador, pérdida y métricas idénticas para los 3 modelos."""
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return modelo


def contar_parametros(modelo: keras.Model) -> dict[str, int]:
    """Devuelve el conteo exacto de parámetros totales, entrenables y congelados."""
    entrenables = int(sum(keras.ops.size(w) for w in modelo.trainable_weights))
    no_entrenables = int(sum(keras.ops.size(w) for w in modelo.non_trainable_weights))
    return {
        "parametros_totales": entrenables + no_entrenables,
        "parametros_entrenables": entrenables,
        "parametros_no_entrenables": no_entrenables,
    }


if __name__ == "__main__":
    print("=" * 72)
    print("RESUMEN DE ARQUITECTURAS KERAS")
    print("=" * 72)
    for nombre_modelo in MODELOS_DISPONIBLES:
        m = compilar_modelo(construir_modelo(nombre_modelo))
        params = contar_parametros(m)
        print(
            f"  {nombre_modelo:12s} | Total: {params['parametros_totales']:>10,} "
            f"| Entrenables: {params['parametros_entrenables']:>9,} "
            f"| Congelados: {params['parametros_no_entrenables']:>10,}"
        )
