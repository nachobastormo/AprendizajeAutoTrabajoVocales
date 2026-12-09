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

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import entrenamiento as cfg  # noqa: E402

MODELOS_DISPONIBLES = ("cnn_propia", "mobilenetv2", "resnet50")


def construir_cnn_propia(
    input_shape: tuple[int, int, int] = (*cfg.TAMANO_IMAGEN, 3),
    num_clases: int = len(cfg.VOCALES_VALIDAS),
) -> keras.Model:
    """Modelo 1: CNN propia desde cero (`Sequential`, estilo mini-VGG).

    La arquitectura se define en `config/entrenamiento.py`:
    - `CNN_BLOQUES`: bloques convolucionales con filtros crecientes. Cada Conv2D va
      seguida de `BatchNormalization` y `ReLU`; cada bloque termina en `MaxPooling2D`
      y, si se indica, en `SpatialDropout2D`.
    - Regularización L2 (`CNN_REGULARIZACION_L2`) en todas las capas con pesos.
    - Clasificador: `GlobalAveragePooling2D` + `Dense(CNN_UNIDADES_DENSA, relu)`
      + `Dropout(CNN_DROPOUT_DENSA)` + `Dense(num_clases, softmax)`.
    """
    reg_l2 = regularizers.l2(cfg.CNN_REGULARIZACION_L2)
    kernel = (cfg.CNN_TAMANO_KERNEL, cfg.CNN_TAMANO_KERNEL)
    pool = (cfg.CNN_TAMANO_POOL, cfg.CNN_TAMANO_POOL)

    capas: list[layers.Layer] = [keras.Input(shape=input_shape, name="imagen_entrada")]

    for filtros, num_convs, spatial_dropout in cfg.CNN_BLOQUES:
        for _ in range(num_convs):
            capas += [
                layers.Conv2D(
                    filtros, kernel, padding="same", use_bias=False, kernel_regularizer=reg_l2
                ),
                layers.BatchNormalization(),
                layers.Activation("relu"),
            ]
        capas.append(layers.MaxPooling2D(pool))
        if spatial_dropout > 0:
            capas.append(layers.SpatialDropout2D(spatial_dropout))

    # Clasificador final
    capas += [
        layers.GlobalAveragePooling2D(),
        layers.Dense(cfg.CNN_UNIDADES_DENSA, activation="relu", kernel_regularizer=reg_l2),
        layers.Dropout(cfg.CNN_DROPOUT_DENSA),
        layers.Dense(num_clases, activation="softmax", name="salida_vocales"),
    ]
    return keras.Sequential(capas, name="cnn_propia")


def construir_mobilenetv2(
    input_shape: tuple[int, int, int] = (*cfg.TAMANO_IMAGEN, 3),
    num_clases: int = len(cfg.VOCALES_VALIDAS),
    entrenar_base: bool = cfg.TL_ENTRENAR_BASE,
) -> keras.Model:
    """Modelo 2: Transfer Learning con `MobileNetV2` (pesos `imagenet`).

    Por defecto usa estrategia de *Feature Extraction* (`entrenar_base=False`):
    la base preentrenada permanece congelada (con `BatchNormalization` en modo
    inferencia) y se entrena únicamente la cabecera de clasificación de 5 vocales.
    """
    entradas = keras.Input(shape=input_shape, name="imagen_entrada")
    base = applications.MobileNetV2(
        weights=cfg.TL_PESOS,
        include_top=False,
        input_shape=input_shape,
    )
    base.trainable = entrenar_base

    x = base(entradas, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(cfg.TL_DROPOUT_CABECERA, name="dropout_cabecera")(x)
    salidas = layers.Dense(num_clases, activation="softmax", name="salida_vocales")(x)

    return keras.Model(inputs=entradas, outputs=salidas, name="mobilenetv2")


def construir_resnet50(
    input_shape: tuple[int, int, int] = (*cfg.TAMANO_IMAGEN, 3),
    num_clases: int = len(cfg.VOCALES_VALIDAS),
    entrenar_base: bool = cfg.TL_ENTRENAR_BASE,
) -> keras.Model:
    """Modelo 3: Transfer Learning con `ResNet50` (pesos `imagenet`).

    Por defecto usa estrategia de *Feature Extraction* (`entrenar_base=False`),
    con idéntica cabecera de clasificación que `MobileNetV2` para que la
    comparativa entre ambas arquitecturas preentrenadas sea directa y justa.
    """
    entradas = keras.Input(shape=input_shape, name="imagen_entrada")
    base = applications.ResNet50(
        weights=cfg.TL_PESOS,
        include_top=False,
        input_shape=input_shape,
    )
    base.trainable = entrenar_base

    x = base(entradas, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(cfg.TL_DROPOUT_CABECERA, name="dropout_cabecera")(x)
    salidas = layers.Dense(num_clases, activation="softmax", name="salida_vocales")(x)

    return keras.Model(inputs=entradas, outputs=salidas, name="resnet50")


def construir_modelo(
    nombre: str,
    input_shape: tuple[int, int, int] = (*cfg.TAMANO_IMAGEN, 3),
    num_clases: int = len(cfg.VOCALES_VALIDAS),
    entrenar_base: bool = cfg.TL_ENTRENAR_BASE,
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
    learning_rate: float = cfg.LEARNING_RATE,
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
