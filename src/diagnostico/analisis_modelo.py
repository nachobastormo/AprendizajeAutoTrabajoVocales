"""Diagnóstico de un modelo entrenado sobre su conjunto de Test.

El split y el tamaño de imagen se leen de `metricas.json` de la versión, así que el
diagnóstico usa exactamente la división con la que se entrenó (incluida la persona
dejada fuera, si la hay). Genera en `resultados/diagnostico/modelo/`:
- `predicciones_test.csv`: una fila por imagen de Test con la predicción y la confianza
- `matriz_por_tanda.png`: matrices de confusión separadas por tanda de luz
- `precision_por_persona.png`: acierto por persona
- `embeddings.png`: t-SNE de la penúltima capa, coloreado por vocal y por persona
- `silhouette.csv`: cuánto se agrupan los embeddings por vocal frente a por persona
- `gradcam_errores.png`: dónde mira la red en las fotos que falla (solo cnn_propia)
"""

from __future__ import annotations

import sys
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, silhouette_score

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import diagnostico as cfg_diag  # noqa: E402
from config import entrenamiento as cfg  # noqa: E402
from src import versiones  # noqa: E402
from src import graficas  # noqa: E402
from src.entrenamiento.data_pipeline import cargar_datasets, obtener_preprocesador  # noqa: E402

from src.graficas import plt  # noqa: E402


def cargar_modelo(clave: str, version: int) -> keras.Model:
    return keras.models.load_model(versiones.ruta_modelo(clave, version), compile=False)


def cargar_test(clave: str, datos: dict) -> tuple[tf.data.Dataset, dict]:
    tamano = datos["tamano"]
    _, _, test_ds, info = cargar_datasets(
        modelo=clave,
        tamano_imagen=(tamano, tamano),
        archivo_splits=datos["archivo_splits"],
    )
    return test_ds, info


def predecir_test(modelo: keras.Model, test_ds: tf.data.Dataset, info: dict) -> pd.DataFrame:
    probs = modelo.predict(test_ds, verbose=0)

    df = info["df_test"].copy()
    clases = cfg.VOCALES_VALIDAS
    for idx, vocal in enumerate(clases):
        df[f"p_{vocal}"] = probs[:, idx]
    df["prediccion"] = [clases[i] for i in probs.argmax(axis=1)]
    df["confianza"] = probs.max(axis=1)
    df["correcto"] = df["prediccion"] == df["etiqueta"]
    df["numero"] = df["nombre_imagen"].str.extract(r"_(\d{4})")[0].astype(int)
    df["tanda"] = np.where(df["numero"] <= cfg_diag.UMBRAL_TANDA, "tanda 1", "tanda 2")
    return df


def grafica_matriz_por_tanda(df: pd.DataFrame, carpeta: Path) -> None:
    clases = cfg.VOCALES_VALIDAS
    tandas = sorted(df["tanda"].unique())
    fig, ejes = plt.subplots(1, len(tandas), figsize=(5 * len(tandas), 4.5))
    ejes = np.atleast_1d(ejes)
    for ax, tanda in zip(ejes, tandas):
        sub = df[df["tanda"] == tanda]
        matriz = confusion_matrix(sub["etiqueta"], sub["prediccion"], labels=clases)
        graficas.matriz_confusion(ax, matriz, clases, f"{tanda} (n={len(sub)})")
    graficas.guardar(fig, carpeta / "matriz_por_tanda.png")


def grafica_precision_por_persona(df: pd.DataFrame, carpeta: Path) -> None:
    precision = df.groupby("usuario")["correcto"].mean().mul(100).round(2)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(precision.index, precision.values, color="#4a7fb0")
    for i, valor in enumerate(precision.values):
        ax.text(i, valor + 0.2, f"{valor:.1f}%", ha="center")
    ax.set_ylim(min(90, precision.min() - 2), 101)
    ax.set_ylabel("Acierto (%)")
    ax.set_title("Acierto en Test por persona")
    graficas.guardar(fig, carpeta / "precision_por_persona.png")


def extraer_embeddings(modelo: keras.Model, test_ds: tf.data.Dataset) -> np.ndarray:
    penultima = keras.Model(modelo.inputs, modelo.layers[-2].output)
    return penultima.predict(test_ds, verbose=0)


def grafica_embeddings(
    embeddings: np.ndarray, df: pd.DataFrame, carpeta: Path
) -> pd.DataFrame:
    proyeccion = TSNE(
        n_components=2,
        perplexity=min(cfg_diag.PERPLEXITY_TSNE, len(df) - 1),
        random_state=cfg.SEMILLA_ALEATORIA,
        init="pca",
        learning_rate="auto",
    ).fit_transform(embeddings)

    fig, ejes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, columna, titulo in zip(
        ejes, ["etiqueta", "usuario"], ["Coloreado por vocal", "Coloreado por persona"]
    ):
        for valor in sorted(df[columna].unique()):
            mascara = (df[columna] == valor).to_numpy()
            ax.scatter(proyeccion[mascara, 0], proyeccion[mascara, 1], s=8, alpha=0.6, label=valor)
        ax.set_title(titulo)
        ax.legend(markerscale=2)
        ax.set_xticks([])
        ax.set_yticks([])
    graficas.guardar(fig, carpeta / "embeddings.png")

    filas = []
    for columna in ["etiqueta", "usuario"]:
        if df[columna].nunique() < 2:
            continue
        puntuacion = silhouette_score(embeddings, df[columna].to_numpy())
        filas.append({"agrupado_por": columna, "silhouette": round(float(puntuacion), 4)})
    silhouette = pd.DataFrame(filas)
    silhouette.to_csv(carpeta / "silhouette.csv", index=False)
    return silhouette


def ultima_capa_convolucional(modelo: keras.Model) -> keras.layers.Layer:
    for capa in reversed(modelo.layers):
        if isinstance(capa, keras.layers.Conv2D):
            return capa
    raise ValueError("El modelo no tiene capas Conv2D para Grad-CAM.")


def mapa_gradcam(
    modelo: keras.Model, capa: keras.layers.Layer, imagen: tf.Tensor, clase: int, tamano: int
) -> np.ndarray:
    x = imagen[None, ...]
    with tf.GradientTape() as cinta:
        # Las versiones de cnn_propia son una cadena de capas; si `layers` incluye el InputLayer, se salta.
        for capa_i in modelo.layers:
            if isinstance(capa_i, keras.layers.InputLayer):
                continue
            x = capa_i(x, training=False)
            if capa_i is capa:
                activaciones = x
                cinta.watch(activaciones)
        puntuacion = x[:, clase]
    gradientes = cinta.gradient(puntuacion, activaciones)
    pesos = tf.reduce_mean(gradientes, axis=(1, 2))
    mapa = tf.nn.relu(tf.reduce_sum(activaciones * pesos[:, None, None, :], axis=-1))[0]
    mapa = mapa / (tf.reduce_max(mapa) + 1e-8)
    return tf.image.resize(mapa[..., None], (tamano, tamano)).numpy()[..., 0]


def grafica_gradcam_errores(
    modelo: keras.Model, clave: str, df: pd.DataFrame, carpeta: Path, tamano: int
) -> None:
    errores = df[~df["correcto"]].sort_values("confianza", ascending=False).head(cfg_diag.MAX_EJEMPLOS_GRADCAM)
    if errores.empty:
        return

    preprocesar = obtener_preprocesador(clave)
    capa = ultima_capa_convolucional(modelo)
    clases = list(cfg.VOCALES_VALIDAS)
    n = len(errores)
    fig, ejes = plt.subplots(2, n, figsize=(2.6 * n, 5.6), squeeze=False)

    for col, fila in enumerate(errores.itertuples(index=False)):
        # La misma foto que vio el modelo (sin fondo o en gris, según la versión).
        ruta = RAIZ_PROYECTO / fila.ruta_relativa
        crudo = np.asarray(
            Image.open(ruta).convert("RGB").resize((tamano, tamano)), dtype=np.float32
        )
        entrada = preprocesar(tf.constant(crudo))
        clase_predicha = clases.index(fila.prediccion)
        mapa = mapa_gradcam(modelo, capa, entrada, clase_predicha, tamano)

        ejes[0, col].imshow(crudo.astype(np.uint8))
        ejes[0, col].set_title(f"Real {fila.etiqueta}", fontsize=9)
        ejes[1, col].imshow(crudo.astype(np.uint8))
        ejes[1, col].imshow(mapa, cmap="jet", alpha=0.45)
        ejes[1, col].set_title(f"Pred. {fila.prediccion} ({fila.confianza * 100:.0f}%)", fontsize=9)
        for ax in ejes[:, col]:
            ax.axis("off")
    graficas.guardar(fig, carpeta / "gradcam_errores.png")


def ejecutar(carpeta_salida: Path, clave: str, version: int) -> None:
    carpeta = carpeta_salida / "modelo" / versiones.nombre_versionado(clave, version)
    carpeta.mkdir(parents=True, exist_ok=True)

    datos = versiones.configuracion_datos(clave, version)
    modelo = cargar_modelo(clave, version)
    test_ds, info = cargar_test(clave, datos)

    df = predecir_test(modelo, test_ds, info)
    df.to_csv(carpeta / "predicciones_test.csv", index=False)

    grafica_matriz_por_tanda(df, carpeta)
    grafica_precision_por_persona(df, carpeta)

    embeddings = extraer_embeddings(modelo, test_ds)
    silhouette = grafica_embeddings(embeddings, df, carpeta)
    print(silhouette.to_string(index=False))

    if clave == "cnn_propia":
        grafica_gradcam_errores(modelo, clave, df, carpeta, datos["tamano"])
