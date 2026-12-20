"""Pipeline de carga, división estratificada y preprocesamiento del dataset LSE.

Responsabilidades:
1. Generar la división Train / Validation / Test de cada versión (al azar, con una
   persona fuera o con sesiones fuera) y guardarla en `metadata/generados/splits/`.
2. Garantizar estratificación por clase (`etiqueta`) y persona (`usuario`),
   agrupando cada imagen original con su copia invertida (`_flip`) en el mismo
   conjunto para evitar fuga de datos (*data leakage*) entre Train y Val/Test.
3. Construir pipelines `tf.data.Dataset` listos para Keras con el
   preprocesamiento específico de cada arquitectura:
   - `cnn_propia`: normalización [0, 1]
   - `mobilenetv2`: `keras.applications.mobilenet_v2.preprocess_input` ([-1, 1])
   - `resnet50`: `keras.applications.resnet50.preprocess_input` (BGR + ImageNet)

Los repartos guardados no se regeneran: si el fichero existe, se lee tal cual. Con
`etiquetas.csv` cambiado desde entonces, regenerarlo daría otro reparto.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import cnn_propia as cfg_cnn  # noqa: E402
from config import entrenamiento as cfg  # noqa: E402
from src.preparacion.gris_clahe import LADO as LADO_CLAHE  # noqa: E402
from src.preparacion.gris_clahe import gris_clahe  # noqa: E402

CLASES = list(cfg.VOCALES_VALIDAS)
CLASE_A_ID = {vocal: idx for idx, vocal in enumerate(CLASES)}

MODELOS_SOPORTADOS = ("cnn_propia", "mobilenetv2", "resnet50")

# Copia del dataset que usa cada valor de `imagen` en config/cnn_propia.py
CARPETAS_IMAGEN = {
    "original": cfg.CARPETA_DATASET,
    "sin_fondo": cfg.CARPETA_DATASET_SIN_FONDO,
    "gris_clahe": cfg.CARPETA_DATASET_GRIS_CLAHE,
}

AUTOTUNE = tf.data.AUTOTUNE


def leer_etiquetas(archivo_csv: str | Path = cfg.ARCHIVO_CSV) -> pd.DataFrame:
    """`etiquetas.csv` con `es_flip`, `imagen_base`, `sesion_base` (sin `_flip`) y `excluida`
    (foto mal etiquetada, o espejo de una, según `FOTOS_EXCLUIDAS`)."""
    df = pd.read_csv(RAIZ_PROYECTO / archivo_csv)
    df["es_flip"] = df["nombre_imagen"].str.contains("_flip", regex=False)
    df["imagen_base"] = df["nombre_imagen"].str.replace("_flip.", ".", regex=False)
    df["sesion_base"] = df["sesion"].str.replace("_flip", "", regex=False)
    excluidas = pd.read_csv(RAIZ_PROYECTO / cfg_cnn.FOTOS_EXCLUIDAS)["nombre_imagen"]
    df["excluida"] = df["imagen_base"].isin(excluidas)
    return df


def generar_splits(
    archivo_csv: str | Path = cfg.ARCHIVO_CSV,
    archivo_salida: str | Path = cfg.ARCHIVO_SPLITS,
    carpeta_dataset: str | Path = cfg.CARPETA_DATASET,
    prop_train: float = cfg.PROPORCION_TRAIN,
    prop_val: float = cfg.PROPORCION_VAL,
    prop_test: float = cfg.PROPORCION_TEST,
    semilla: int = cfg.SEMILLA_ALEATORIA,
    forzar: bool = False,
    persona_test: str | None = None,
    sesiones_test: list[str] | None = None,
    archivo_excluidas: str | Path | None = None,
    excluir_sesiones: list[str] | None = None,
    carpeta_imagenes: str | Path | None = None,
    solo_con_mano: bool = False,
) -> pd.DataFrame:
    """Genera y guarda un fichero de splits con división estratificada sin fuga de datos.

    Estrategia:
    - Se agrupan las imágenes en pares (`original` + `_flip`) mediante `imagen_base`.
    - Por defecto se divide a nivel de imagen base con estratificación conjunta
      (`etiqueta` + `usuario`) en 70% Train, 15% Validation y 15% Test.
    - Con `persona_test`, todas las imágenes de esa persona van a Test; con
      `sesiones_test`, esas sesiones enteras. El resto se reparte en Train y Validation
      (proporción Validation / (Train + Validation)).
    - Tanto la imagen original como su copia `_flip` reciben el mismo `split`,
      evitando que una foto caiga en Train y su reflejo exacto en Validation o Test.
    - `excluir_sesiones` quita esas sesiones (y sus espejos) antes de repartir: con las
      sesiones añadidas después fuera, el reparto es el mismo que antes de añadirlas.
    - `carpeta_imagenes` hace que las rutas apunten a otra copia del dataset con los
      mismos nombres (`dataset_derivados/sin_fondo/` o `dataset_derivados/gris_clahe/`).
    - `solo_con_mano` y `archivo_excluidas` quitan fotos después de repartir, para que
      el reparto del resto sea el mismo que sin quitarlas y las versiones se puedan
      comparar. `solo_con_mano` quita las fotos en las que MediaPipe no encontró la mano
      (`ARCHIVO_FALLOS_SIN_FONDO`), que son las que faltan en `dataset_derivados/sin_fondo/`;
      `archivo_excluidas` (CSV con `nombre_imagen`) quita esas fotos y sus `_flip`.
    """
    ruta_csv = RAIZ_PROYECTO / archivo_csv
    ruta_salida = RAIZ_PROYECTO / archivo_salida
    ruta_dataset = RAIZ_PROYECTO / carpeta_dataset

    if ruta_salida.exists() and not forzar:
        return pd.read_csv(ruta_salida)

    if not np.isclose(prop_train + prop_val + prop_test, 1.0):
        raise ValueError("Las proporciones de train, val y test deben sumar 1.0.")

    df = leer_etiquetas(archivo_csv)

    etiquetas_invalidas = set(df["etiqueta"].unique()) - set(CLASES)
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
    if excluir_sesiones is not None:
        desconocidas = set(excluir_sesiones) - set(df["sesion_base"])
        if desconocidas:
            raise ValueError(f"Sesiones a excluir no encontradas en el CSV: {sorted(desconocidas)}")
        quitar = df["sesion_base"].isin(excluir_sesiones)
        print(f"Sesiones excluidas: {int(quitar.sum())} fotos contando espejos.")
        df = df[~quitar].reset_index(drop=True)

    # Se reparte por imagen base para que una foto y su _flip caigan en el mismo conjunto.
    bases = (
        df[["imagen_base", "etiqueta", "usuario", "sesion_base"]]
        .drop_duplicates(subset=["imagen_base"])
        .reset_index(drop=True)
    )

    def repartir(tabla: pd.DataFrame, proporcion: float):
        return train_test_split(
            tabla,
            test_size=proporcion,
            stratify=tabla["etiqueta"] + "_" + tabla["usuario"],
            random_state=semilla,
        )

    if persona_test is None and sesiones_test is None:
        bases_train, bases_temp = repartir(bases, prop_val + prop_test)
        bases_val, bases_test = repartir(bases_temp, prop_test / (prop_val + prop_test))
    else:
        if sesiones_test is not None:
            desconocidas = set(sesiones_test) - set(bases["sesion_base"])
            if desconocidas:
                raise ValueError(f"Sesiones no encontradas en el CSV: {sorted(desconocidas)}")
            en_test = bases["sesion_base"].isin(sesiones_test)
        else:
            en_test = bases["usuario"] == persona_test
            if not en_test.any():
                raise ValueError(f"No hay imágenes de la persona '{persona_test}' en {ruta_csv}.")
        bases_test, resto = bases[en_test], bases[~en_test]
        bases_train, bases_val = repartir(resto, prop_val / (prop_train + prop_val))

    mapa_split = {}
    for nombre_split, tabla in (("train", bases_train), ("val", bases_val), ("test", bases_test)):
        mapa_split.update(dict.fromkeys(tabla["imagen_base"], nombre_split))
    df["split"] = df["imagen_base"].map(mapa_split)

    # Ruta relativa al proyecto para que funcione en los portátiles de todo el grupo
    carpeta_rutas = carpeta_imagenes if carpeta_imagenes is not None else carpeta_dataset
    df["ruta_relativa"] = df.apply(
        lambda fila: Path(carpeta_rutas, fila["etiqueta"], fila["nombre_imagen"]).as_posix(),
        axis=1,
    )
    if solo_con_mano:
        sin_mano = set(pd.read_csv(RAIZ_PROYECTO / cfg.ARCHIVO_FALLOS_SIN_FONDO)["nombre_imagen"])
        quitar = df["imagen_base"].isin(sin_mano)
        print(f"Solo con mano: se descartan {int(quitar.sum())} fotos en las que MediaPipe no encontró la mano.")
        df = df[~quitar]
    faltan = ~df["ruta_relativa"].map(lambda r: (RAIZ_PROYECTO / r).exists())
    if faltan.any():
        raise FileNotFoundError(
            f"Faltan {int(faltan.sum())} fotos en {carpeta_rutas}/ (ejemplo: "
            f"{df.loc[faltan, 'ruta_relativa'].iloc[0]}). Genera esa carpeta con su script de "
            "src/preparacion/; para dataset_derivados/sin_fondo/ hace falta además `solo_con_mano`."
        )
    if archivo_excluidas is not None:
        excluidas = set(pd.read_csv(RAIZ_PROYECTO / archivo_excluidas)["nombre_imagen"])
        desconocidas = excluidas - set(pd.read_csv(ruta_csv)["nombre_imagen"])
        if desconocidas:
            raise ValueError(f"Fotos excluidas que no están en {ruta_csv}: {sorted(desconocidas)[:5]}")
        quitar = df["imagen_base"].isin(excluidas)
        print(f"Excluidas ({archivo_excluidas}): {int(quitar.sum())} fotos contando espejos.")
        df = df[~quitar]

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

    conjuntos = [set(df_salida.loc[df_salida["split"] == s, "imagen_base"]) for s in ("train", "val", "test")]
    if conjuntos[0] & conjuntos[1] or conjuntos[0] & conjuntos[2] or conjuntos[1] & conjuntos[2]:
        raise RuntimeError("Se detectó fuga de datos (imagen_base compartida entre splits).")

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    df_salida.to_csv(ruta_salida, index=False)
    return df_salida


def obtener_capa_augmentation(semilla: int = cfg.SEMILLA_ALEATORIA) -> keras.Sequential:
    """Crea una capa de Data Augmentation orientada a robustez en webcam en directo.

    Se aplica sobre imágenes en rango [0, 255] antes del `preprocess_input` específico
    de cada arquitectura. Incluye variación de brillo y contraste para reducir el
    *domain shift* lumínico entre el dataset y la webcam en vivo.

    No se incluye inversión horizontal (`RandomFlip`) porque el dataset ya contiene las
    copias `_flip` representando ambas manos de forma explícita.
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
    if modelo == "cnn_propia":
        return lambda img: tf.cast(img, tf.float32) / 255.0
    if modelo == "mobilenetv2":
        return keras.applications.mobilenet_v2.preprocess_input
    if modelo == "resnet50":
        return keras.applications.resnet50.preprocess_input
    raise ValueError(f"Modelo '{modelo}' no soportado. Usa uno de: {MODELOS_SOPORTADOS}")


def _leer_imagen(ruta: tf.Tensor, tamano: tuple[int, int]) -> tf.Tensor:
    """JPEG -> RGB float32 [0, 255] de `tamano` (bilineal)."""
    imagen = tf.io.decode_jpeg(tf.io.read_file(ruta), channels=3)
    return tf.cast(tf.image.resize(imagen, tamano, method="bilinear"), tf.float32)


def _en_lotes(ds: tf.data.Dataset, batch_size: int, preprocesar, augmentation=None) -> tf.data.Dataset:
    """Agrupa en lotes y aplica augmentation (si lo hay) y el preprocesado a la imagen,
    el primer elemento de cada muestra."""
    ds = ds.batch(batch_size)
    if augmentation is not None:
        ds = ds.map(lambda x, *resto: (augmentation(x, training=True), *resto), num_parallel_calls=AUTOTUNE)
    return ds.map(lambda x, *resto: (preprocesar(x), *resto), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)


def dataset_imagenes(
    rutas: list[str],
    objetivos,
    tamano_imagen: tuple[int, int],
    batch_size: int,
    preprocesar,
    mezclar: bool = False,
    augmentation: keras.Sequential | None = None,
    semilla: int = cfg.SEMILLA_ALEATORIA,
) -> tf.data.Dataset:
    """`(imagen, objetivo)` por lotes. `objetivos` puede ser un array o un dict de arrays."""
    ds = tf.data.Dataset.from_tensor_slices((rutas, objetivos))
    if mezclar:
        ds = ds.shuffle(buffer_size=len(rutas), seed=semilla, reshuffle_each_iteration=True)
    ds = ds.map(lambda r, y: (_leer_imagen(r, tamano_imagen), y), num_parallel_calls=AUTOTUNE)
    return _en_lotes(ds, batch_size, preprocesar, augmentation)


def predecir(modelo: keras.Model, rutas: list[str], tamano: int, clave: str = "cnn_propia") -> np.ndarray:
    """Probabilidades de `modelo` para una lista de fotos, con el preprocesado de `clave`."""
    preprocesar = obtener_preprocesador(clave)
    ds = (
        tf.data.Dataset.from_tensor_slices([str(r) for r in rutas])
        .map(lambda r: preprocesar(_leer_imagen(r, (tamano, tamano))), num_parallel_calls=AUTOTUNE)
        .batch(64)
    )
    return modelo.predict(ds, verbose=0)


def _gris_clahe_tf(imagen_rgb: tf.Tensor) -> tf.Tensor:
    """`gris_clahe` (OpenCV) dentro de `tf.data`, sobre una imagen RGB [0, 255] de `LADO_CLAHE`."""

    def aplicar(x: np.ndarray) -> np.ndarray:
        bgr = cv2.cvtColor(np.clip(np.round(x), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        return gris_clahe(bgr).astype(np.float32)

    salida = tf.numpy_function(aplicar, [imagen_rgb], tf.float32)
    salida.set_shape(imagen_rgb.shape)
    return salida


def _train_compuesto(
    train: pd.DataFrame,
    tamano_imagen: tuple[int, int],
    batch_size: int,
    semilla: int,
    preprocesar,
    capa_aug,
    prob_fondo: float,
    gris_clahe_entrada: bool,
) -> tuple[tf.data.Dataset, int]:
    """Train compuesto a partir de la foto original, su máscara y un fondo del banco.

    Ver `cargar_datasets`. Devuelve también el número de fondos del banco.
    """
    y_train = train["clase_id"].to_numpy(np.int32)
    cuenta = np.bincount(y_train, minlength=len(CLASES))
    pesos = (len(y_train) / (len(cuenta) * cuenta))[y_train].astype(np.float32)

    originales = np.array([
        str(RAIZ_PROYECTO / cfg.CARPETA_DATASET / e / n) for e, n in zip(train["etiqueta"], train["nombre_imagen"])
    ])
    mascaras = np.array([
        str(RAIZ_PROYECTO / cfg.CARPETA_MASCARAS / e / n.replace(".jpg", ".png"))
        for e, n in zip(train["etiqueta"], train["nombre_imagen"])
    ])
    tamano_composicion = (LADO_CLAHE, LADO_CLAHE) if gris_clahe_entrada else tamano_imagen

    def leer_mascara(ruta):
        mascara = tf.cast(tf.io.decode_png(tf.io.read_file(ruta), channels=1), tf.float32) / 255.0
        return tf.image.resize(mascara, tamano_composicion, method="bilinear")

    def leer_fondo(ruta):
        fondo = _leer_imagen(ruta, tamano_composicion)
        fondo = tf.image.random_flip_up_down(tf.image.random_flip_left_right(fondo))
        return tf.clip_by_value(fondo * tf.random.uniform([], 0.6, 1.4), 0.0, 255.0)

    def componer(ruta, ruta_mascara, etiqueta, peso, ruta_fondo):
        imagen = _leer_imagen(ruta, tamano_composicion)
        mascara = leer_mascara(ruta_mascara)
        fondo = tf.cond(tf.random.uniform([]) < prob_fondo, lambda: leer_fondo(ruta_fondo), lambda: imagen)
        imagen = imagen * mascara + fondo * (1.0 - mascara)
        if gris_clahe_entrada:
            imagen = tf.image.resize(_gris_clahe_tf(imagen), tamano_imagen, method="bilinear")
        return imagen, etiqueta, peso

    fondos = pd.read_csv(RAIZ_PROYECTO / cfg.ARCHIVO_FONDOS)["ruta_relativa"]
    rutas_fondos = tf.data.Dataset.from_tensor_slices([str(RAIZ_PROYECTO / r) for r in fondos])
    rutas_fondos = rutas_fondos.shuffle(len(fondos), seed=semilla, reshuffle_each_iteration=True).repeat()

    train_ds = tf.data.Dataset.from_tensor_slices(
        (originales, mascaras, y_train, pesos)
    ).shuffle(len(train), seed=semilla, reshuffle_each_iteration=True)
    train_ds = tf.data.Dataset.zip((train_ds, rutas_fondos)).map(
        lambda datos, ruta_fondo: componer(*datos, ruta_fondo), num_parallel_calls=AUTOTUNE
    )
    return _en_lotes(train_ds, batch_size, preprocesar, capa_aug), len(fondos)


def cargar_datasets(
    modelo: str = "cnn_propia",
    archivo_splits: str | Path = cfg.ARCHIVO_SPLITS,
    tamano_imagen: tuple[int, int] = cfg.TAMANO_IMAGEN,
    batch_size: int = cfg.BATCH_SIZE,
    semilla: int = cfg.SEMILLA_ALEATORIA,
    data_augmentation: bool = False,
    prob_fondo: float = 0.0,
    gris_clahe_entrada: bool = False,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, dict]:
    """Carga `(train_ds, val_ds, test_ds, info)` listos para `model.fit()` en Keras.

    Si el fichero de splits todavía no existe, genera un reparto al azar. Val y Test son
    siempre la foto del split tal cual con su vocal; Train también, salvo con `prob_fondo`:
    - Train parte de la foto original en color (`CARPETA_DATASET`) y, con probabilidad
      `prob_fondo`, se le cambia el fondo por uno del banco (`ARCHIVO_FONDOS`) usando la
      máscara de la mano.
    - Con `gris_clahe_entrada`, Train se compone a `LADO_CLAHE` px y después se le aplica
      `gris_clahe`, igual que a `dataset_derivados/gris_clahe/`; Val y Test usan las fotos
      del split (las de `dataset_derivados/gris_clahe/`).
    - Las clases se compensan con pesos por muestra; en el caso simple las compensa
      `entrenar.py` con `class_weight`.
    """
    ruta_splits = RAIZ_PROYECTO / archivo_splits
    if ruta_splits.exists():
        df = pd.read_csv(ruta_splits)
    else:
        df = generar_splits(archivo_salida=archivo_splits, semilla=semilla)

    preprocesar = obtener_preprocesador(modelo)
    capa_aug = obtener_capa_augmentation(semilla=semilla) if data_augmentation else None
    partes = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}

    def de_split(nombre: str, **kwargs) -> tf.data.Dataset:
        parte = partes[nombre]
        rutas = [str(RAIZ_PROYECTO / r) for r in parte["ruta_relativa"]]
        return dataset_imagenes(
            rutas, parte["clase_id"].to_numpy(np.int32), tamano_imagen, batch_size, preprocesar, **kwargs
        )

    num_fondos = None
    if prob_fondo > 0:
        train_ds, num_fondos = _train_compuesto(
            partes["train"], tamano_imagen, batch_size, semilla, preprocesar, capa_aug,
            prob_fondo, gris_clahe_entrada,
        )
    else:
        train_ds = de_split("train", mezclar=True, augmentation=capa_aug, semilla=semilla)
    val_ds = de_split("val")
    test_ds = de_split("test")

    info = {
        "clases": CLASES,
        "num_clases": len(CLASES),
        "num_train": len(partes["train"]),
        "num_val": len(partes["val"]),
        "num_test": len(partes["test"]),
        "y_train": partes["train"]["clase_id"].to_numpy(np.int32),
        "y_test": partes["test"]["clase_id"].to_numpy(np.int32),
        "df_test": partes["test"],
        "num_fondos": num_fondos,
    }
    return train_ds, val_ds, test_ds, info
