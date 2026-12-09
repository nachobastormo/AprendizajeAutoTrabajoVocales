"""Pipeline de carga, división estratificada y preprocesamiento del dataset LSE.

Responsabilidades:
1. Generar una división reproducible Train / Validation / Test (70% / 15% / 15%)
   guardada en `metadata/splits.csv` para que los 3 modelos en Keras se evalúen
   sobre exactamente las mismas imágenes.
2. Garantizar estratificación por clase (`etiqueta`) y persona (`usuario`),
   agrupando cada imagen original con su copia invertida (`_flip`) en el mismo
   conjunto para evitar fuga de datos (*data leakage*) entre Train y Val/Test.
3. Construir pipelines `tf.data.Dataset` listos para Keras con el
   preprocesamiento específico de cada arquitectura:
   - `cnn_propia`: normalización [0, 1]
   - `mobilenetv2`: `keras.applications.mobilenet_v2.preprocess_input` ([-1, 1])
   - `resnet50`: `keras.applications.resnet50.preprocess_input` (BGR + ImageNet)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

# Permitir ejecutar el script directamente (`python src/entrenamiento/data_pipeline.py`)
RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import entrenamiento as cfg  # noqa: E402

CLASE_A_ID = {vocal: idx for idx, vocal in enumerate(cfg.VOCALES_VALIDAS)}
ID_A_CLASE = {idx: vocal for vocal, idx in CLASE_A_ID.items()}

MODELOS_SOPORTADOS = ("cnn_propia", "mobilenetv2", "resnet50")


def _nombre_imagen_base(nombre_archivo: str) -> str:
    """Devuelve el nombre base eliminando el sufijo `_flip` para agrupar pares espejo."""
    return nombre_archivo.replace("_flip.jpg", ".jpg").replace("_flip.png", ".png")


def generar_splits(
    archivo_csv: str | Path = cfg.ARCHIVO_CSV,
    archivo_salida: str | Path = cfg.ARCHIVO_SPLITS,
    carpeta_dataset: str | Path = cfg.CARPETA_DATASET,
    prop_train: float = cfg.PROPORCION_TRAIN,
    prop_val: float = cfg.PROPORCION_VAL,
    prop_test: float = cfg.PROPORCION_TEST,
    semilla: int = cfg.SEMILLA_ALEATORIA,
    forzar: bool = False,
) -> pd.DataFrame:
    """Genera y guarda `metadata/splits.csv` con división estratificada sin fuga de datos.

    Estrategia:
    - Se agrupan las 8.200 imágenes en 4.100 pares (`original` + `_flip`) mediante
      `imagen_base`.
    - Se divide a nivel de imagen base con estratificación conjunta (`etiqueta` +
      `usuario`) en 70% Train, 15% Validation y 15% Test.
    - Tanto la imagen original como su copia `_flip` reciben el mismo `split`,
      evitando que una foto caiga en Train y su reflejo exacto en Validation o Test.
    """
    ruta_csv = RAIZ_PROYECTO / archivo_csv
    ruta_salida = RAIZ_PROYECTO / archivo_salida
    ruta_dataset = RAIZ_PROYECTO / carpeta_dataset

    if ruta_salida.exists() and not forzar:
        return pd.read_csv(ruta_salida)

    if not np.isclose(prop_train + prop_val + prop_test, 1.0):
        raise ValueError("Las proporciones de train, val y test deben sumar 1.0.")

    df = pd.read_csv(ruta_csv)

    # Validar etiquetas esperadas y existencia en disco
    etiquetas_invalidas = set(df["etiqueta"].unique()) - set(cfg.VOCALES_VALIDAS)
    if etiquetas_invalidas:
        raise ValueError(f"Etiquetas desconocidas en CSV: {etiquetas_invalidas}")

    df["ruta"] = df.apply(
        lambda fila: (ruta_dataset / fila["etiqueta"] / fila["nombre_imagen"]).as_posix(),
        axis=1,
    )
    faltantes = df[~df["ruta"].map(os.path.exists)]
    if not faltantes.empty:
        raise FileNotFoundError(
            f"Faltan {len(faltantes)} imágenes referenciadas en {ruta_csv}. "
            f"Ejemplo: {faltantes.iloc[0]['ruta']}"
        )

    df["clase_id"] = df["etiqueta"].map(CLASE_A_ID)
    df["es_flip"] = df["nombre_imagen"].str.contains("_flip", regex=False)
    df["imagen_base"] = df["nombre_imagen"].map(_nombre_imagen_base)

    # Tabla única por imagen base para evitar leakage entre original y _flip
    bases = (
        df[["imagen_base", "etiqueta", "usuario"]]
        .drop_duplicates(subset=["imagen_base"])
        .reset_index(drop=True)
    )
    clave_estratificacion = bases["etiqueta"] + "_" + bases["usuario"]

    bases_train, bases_temp = train_test_split(
        bases,
        test_size=(prop_val + prop_test),
        stratify=clave_estratificacion,
        random_state=semilla,
    )

    proporcion_test_en_temp = prop_test / (prop_val + prop_test)
    clave_temp = bases_temp["etiqueta"] + "_" + bases_temp["usuario"]
    bases_val, bases_test = train_test_split(
        bases_temp,
        test_size=proporcion_test_en_temp,
        stratify=clave_temp,
        random_state=semilla,
    )

    mapa_split = {}
    for nombre in bases_train["imagen_base"]:
        mapa_split[nombre] = "train"
    for nombre in bases_val["imagen_base"]:
        mapa_split[nombre] = "val"
    for nombre in bases_test["imagen_base"]:
        mapa_split[nombre] = "test"

    df["split"] = df["imagen_base"].map(mapa_split)

    # Guardar ruta relativa al proyecto para que funcione en los portátiles de todo el grupo
    df["ruta_relativa"] = df.apply(
        lambda fila: Path(carpeta_dataset, fila["etiqueta"], fila["nombre_imagen"]).as_posix(),
        axis=1,
    )

    columnas_salida = [
        "ruta_relativa",
        "nombre_imagen",
        "etiqueta",
        "clase_id",
        "usuario",
        "es_flip",
        "imagen_base",
        "split",
    ]
    df_salida = df[columnas_salida].copy()

    # Verificación estricta de ausencia de fuga de datos entre splits
    conjuntos = {
        s: set(df_salida.loc[df_salida["split"] == s, "imagen_base"])
        for s in ("train", "val", "test")
    }
    if (
        conjuntos["train"] & conjuntos["val"]
        or conjuntos["train"] & conjuntos["test"]
        or conjuntos["val"] & conjuntos["test"]
    ):
        raise RuntimeError("Se detectó fuga de datos (imagen_base compartida entre splits).")

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    df_salida.to_csv(ruta_salida, index=False)
    return df_salida


def obtener_capa_augmentation(semilla: int = cfg.SEMILLA_ALEATORIA) -> keras.Sequential:
    """Crea una capa de Data Augmentation orientada a robustez en webcam en directo.

    Se aplica sobre imágenes en rango [0, 255] antes del `preprocess_input` específico
    de cada arquitectura. Incluye variación de brillo y contraste para reducir el
    *domain shift* lumínico entre el dataset y la webcam en vivo.

    Nota: No se incluye inversión horizontal (`RandomFlip`) porque el dataset ya
    contiene las copias `_flip` representando ambas manos de forma explícita.
    """
    return keras.Sequential(
        [
            keras.layers.RandomRotation(factor=cfg.AUG_ROTACION, fill_mode="nearest", seed=semilla),
            keras.layers.RandomZoom(
                height_factor=(-cfg.AUG_ZOOM, cfg.AUG_ZOOM), fill_mode="nearest", seed=semilla
            ),
            keras.layers.RandomTranslation(
                height_factor=cfg.AUG_TRASLACION,
                width_factor=cfg.AUG_TRASLACION,
                fill_mode="nearest",
                seed=semilla,
            ),
            keras.layers.RandomBrightness(factor=cfg.AUG_BRILLO, value_range=(0, 255), seed=semilla),
            keras.layers.RandomContrast(factor=cfg.AUG_CONTRASTE, seed=semilla),
        ],
        name="data_augmentation",
    )


def obtener_preprocesador(modelo: str):
    """Devuelve la función de preprocesamiento adecuada para cada arquitectura Keras."""
    modelo = modelo.lower().strip()
    if modelo not in MODELOS_SOPORTADOS:
        raise ValueError(f"Modelo '{modelo}' no soportado. Usa uno de: {MODELOS_SOPORTADOS}")

    if modelo == "cnn_propia":
        return lambda img: tf.cast(img, tf.float32) / 255.0
    if modelo == "mobilenetv2":
        return keras.applications.mobilenet_v2.preprocess_input
    if modelo == "resnet50":
        return keras.applications.resnet50.preprocess_input
    raise ValueError(f"Modelo no reconocido: {modelo}")


def _crear_tf_dataset(
    df_split: pd.DataFrame,
    preprocesar,
    tamano_imagen: tuple[int, int],
    batch_size: int,
    mezclar: bool,
    augmentation: keras.Sequential | None,
    semilla: int,
) -> tf.data.Dataset:
    rutas = [str(RAIZ_PROYECTO / r) for r in df_split["ruta_relativa"].tolist()]
    etiquetas = df_split["clase_id"].astype(np.int32).tolist()

    ds = tf.data.Dataset.from_tensor_slices((rutas, etiquetas))
    if mezclar:
        ds = ds.shuffle(buffer_size=len(rutas), seed=semilla, reshuffle_each_iteration=True)

    def cargar_imagen(ruta: tf.Tensor, etiqueta: tf.Tensor):
        contenido = tf.io.read_file(ruta)
        imagen = tf.io.decode_jpeg(contenido, channels=3)
        imagen = tf.image.resize(imagen, tamano_imagen, method="bilinear")
        imagen = tf.cast(imagen, tf.float32)
        return imagen, etiqueta

    autotune = tf.data.AUTOTUNE
    ds = ds.map(cargar_imagen, num_parallel_calls=autotune)
    ds = ds.batch(batch_size)

    if augmentation is not None:
        ds = ds.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=autotune,
        )

    ds = ds.map(
        lambda x, y: (preprocesar(x), y),
        num_parallel_calls=autotune,
    )
    ds = ds.prefetch(autotune)
    return ds


def cargar_datasets(
    modelo: str = "cnn_propia",
    batch_size: int = cfg.BATCH_SIZE,
    tamano_imagen: tuple[int, int] = cfg.TAMANO_IMAGEN,
    data_augmentation: bool = False,
    archivo_splits: str | Path = cfg.ARCHIVO_SPLITS,
    semilla: int = cfg.SEMILLA_ALEATORIA,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, dict]:
    """Carga `(train_ds, val_ds, test_ds, info)` listos para `model.fit()` en Keras.

    Si `metadata/splits.csv` todavía no existe, lo genera automáticamente.
    """
    ruta_splits = RAIZ_PROYECTO / archivo_splits
    if not ruta_splits.exists():
        df = generar_splits(archivo_salida=archivo_splits, semilla=semilla)
    else:
        df = pd.read_csv(ruta_splits)

    preprocesar = obtener_preprocesador(modelo)
    capa_aug = obtener_capa_augmentation(semilla=semilla) if data_augmentation else None

    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    train_ds = _crear_tf_dataset(
        df_train,
        preprocesar=preprocesar,
        tamano_imagen=tamano_imagen,
        batch_size=batch_size,
        mezclar=True,
        augmentation=capa_aug,
        semilla=semilla,
    )
    val_ds = _crear_tf_dataset(
        df_val,
        preprocesar=preprocesar,
        tamano_imagen=tamano_imagen,
        batch_size=batch_size,
        mezclar=False,
        augmentation=None,
        semilla=semilla,
    )
    test_ds = _crear_tf_dataset(
        df_test,
        preprocesar=preprocesar,
        tamano_imagen=tamano_imagen,
        batch_size=batch_size,
        mezclar=False,
        augmentation=None,
        semilla=semilla,
    )

    info = {
        "modelo": modelo,
        "clases": list(cfg.VOCALES_VALIDAS),
        "num_clases": len(cfg.VOCALES_VALIDAS),
        "clase_a_id": dict(CLASE_A_ID),
        "id_a_clase": dict(ID_A_CLASE),
        "num_train": len(df_train),
        "num_val": len(df_val),
        "num_test": len(df_test),
        "tamano_imagen": tamano_imagen,
        "batch_size": batch_size,
        "data_augmentation": data_augmentation,
        "y_train": df_train["clase_id"].to_numpy(dtype=np.int32),
        "y_test": df_test["clase_id"].to_numpy(dtype=np.int32),
        "df_test": df_test,
    }
    return train_ds, val_ds, test_ds, info


def mostrar_resumen_splits(df: pd.DataFrame) -> None:
    """Imprime un resumen detallado de la división Train / Val / Test."""
    print("=" * 65)
    print("RESUMEN DE DIVISIÓN ESTRATIFICADA (SIN FUGA DE DATOS _flip)")
    print("=" * 65)
    total = len(df)
    for split in ("train", "val", "test"):
        n = (df["split"] == split).sum()
        print(f"  {split.upper():5s}: {n:4d} imágenes ({n / total * 100:5.2f}%)")
    print(f"  TOTAL: {total:4d} imágenes\n")

    print("Distribución por clase y split:")
    print(pd.crosstab(df["etiqueta"], df["split"], margins=True)[["train", "val", "test", "All"]])
    print("\nDistribución por usuario y split:")
    print(pd.crosstab(df["usuario"], df["split"], margins=True)[["train", "val", "test", "All"]])
    print("\nDistribución original vs _flip por split:")
    print(pd.crosstab(df["es_flip"], df["split"], margins=True)[["train", "val", "test", "All"]])


if __name__ == "__main__":
    df_splits = generar_splits(forzar=True)
    mostrar_resumen_splits(df_splits)

    print("\n" + "=" * 65)
    print("VERIFICACIÓN DE PIPELINES KERAS (1 BATCH POR ARQUITECTURA)")
    print("=" * 65)
    for nombre_modelo in MODELOS_SOPORTADOS:
        train_ds, val_ds, test_ds, info = cargar_datasets(
            modelo=nombre_modelo,
            data_augmentation=(nombre_modelo == "cnn_propia"),
        )
        x_batch, y_batch = next(iter(train_ds))
        print(
            f"  {nombre_modelo:12s} -> batch X: {tuple(x_batch.shape)} {x_batch.dtype.name} "
            f"| rango: [{float(tf.reduce_min(x_batch)):.2f}, {float(tf.reduce_max(x_batch)):.2f}] "
            f"| batch y: {tuple(y_batch.shape)}"
        )
