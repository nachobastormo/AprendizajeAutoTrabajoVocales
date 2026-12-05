"""Script de entrenamiento y evaluación individual en Keras para los 3 modelos LSE.

Uso desde la raíz del proyecto (con `.venv` activado):
    python src/entrenar.py --modelo cnn_propia
    python src/entrenar.py --modelo mobilenetv2
    python src/entrenar.py --modelo resnet50
    python src/entrenar.py --modelo todos

Guarda automáticamente en `modelos/` y `resultados/`:
- `modelos/<modelo>.keras`                 (mejor modelo según `val_loss`)
- `resultados/<modelo>_historial.csv`      (accuracy, loss y lr por época)
- `resultados/<modelo>_metricas.json`      (métricas de test, F1, tiempo, parámetros)
- `resultados/<modelo>_matriz_confusion.csv`
- `resultados/<modelo>_matriz_confusion.png`
- `resultados/<modelo>_curvas.png`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import keras
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

import config  # noqa: E402
from src.data_pipeline import cargar_datasets  # noqa: E402
from src.modelos import (  # noqa: E402
    MODELOS_DISPONIBLES,
    compilar_modelo,
    construir_modelo,
    contar_parametros,
)


def _guardar_curvas(df_historial: pd.DataFrame, nombre_modelo: str, ruta_png: Path) -> None:
    """Genera y guarda las curvas de Accuracy y Loss (Train vs Validation)."""
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.8))

    ejes[0].plot(df_historial["epoch"], df_historial["accuracy"], label="Train", marker="o")
    ejes[0].plot(df_historial["epoch"], df_historial["val_accuracy"], label="Validation", marker="o")
    ejes[0].set_title(f"{nombre_modelo} — Accuracy")
    ejes[0].set_xlabel("Época")
    ejes[0].set_ylabel("Accuracy")
    ejes[0].set_ylim(0, 1.05)
    ejes[0].grid(True, alpha=0.3)
    ejes[0].legend()

    ejes[1].plot(df_historial["epoch"], df_historial["loss"], label="Train", marker="o")
    ejes[1].plot(df_historial["epoch"], df_historial["val_loss"], label="Validation", marker="o")
    ejes[1].set_title(f"{nombre_modelo} — Loss")
    ejes[1].set_xlabel("Época")
    ejes[1].set_ylabel("Loss")
    ejes[1].grid(True, alpha=0.3)
    ejes[1].legend()

    fig.suptitle(f"Evolución del entrenamiento: {nombre_modelo}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)


def _guardar_matriz_confusion(
    cm: np.ndarray, clases: list[str], nombre_modelo: str, ruta_png: Path
) -> None:
    """Genera y guarda la matriz de confusión con anotaciones de conteo y porcentaje."""
    cm_pct = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    etiquetas_celda = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            etiquetas_celda[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=etiquetas_celda,
        fmt="",
        cmap="Blues",
        xticklabels=clases,
        yticklabels=clases,
        cbar=True,
        ax=ax,
    )
    ax.set_title(f"Matriz de confusión en Test — {nombre_modelo}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Etiqueta real")
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)


def _analizar_errores_aeo(cm: np.ndarray, clases: list[str]) -> dict[str, int]:
    """Calcula específicamente los errores de confusión entre las vocales A, E y O."""
    indices = {c: idx for idx, c in enumerate(clases)}
    pares = [("A", "E"), ("E", "A"), ("A", "O"), ("O", "A"), ("E", "O"), ("O", "E")]
    errores = {}
    total_aeo = 0
    for real, pred in pares:
        if real in indices and pred in indices:
            cantidad = int(cm[indices[real], indices[pred]])
            errores[f"{real}_como_{pred}"] = cantidad
            total_aeo += cantidad
    errores["total_errores_AEO"] = total_aeo
    errores["total_errores_globales"] = int(cm.sum() - np.trace(cm))
    return errores


def entrenar_modelo(
    nombre_modelo: str,
    epocas: int = config.EPOCAS,
    batch_size: int = config.BATCH_SIZE,
    learning_rate: float = config.LEARNING_RATE,
    data_augmentation: bool = config.USAR_DATA_AUGMENTATION,
    semilla: int = config.SEMILLA_ALEATORIA,
) -> dict:
    """Entrena, evalúa en Test y guarda todos los artefactos de un modelo."""
    keras.utils.set_random_seed(semilla)

    carpeta_modelos = RAIZ_PROYECTO / config.CARPETA_MODELOS
    carpeta_resultados = RAIZ_PROYECTO / config.CARPETA_RESULTADOS
    carpeta_modelos.mkdir(parents=True, exist_ok=True)
    carpeta_resultados.mkdir(parents=True, exist_ok=True)

    ruta_modelo = carpeta_modelos / f"{nombre_modelo}.keras"
    ruta_historial = carpeta_resultados / f"{nombre_modelo}_historial.csv"
    ruta_metricas = carpeta_resultados / f"{nombre_modelo}_metricas.json"
    ruta_cm_csv = carpeta_resultados / f"{nombre_modelo}_matriz_confusion.csv"
    ruta_cm_png = carpeta_resultados / f"{nombre_modelo}_matriz_confusion.png"
    ruta_curvas_png = carpeta_resultados / f"{nombre_modelo}_curvas.png"

    print("\n" + "=" * 72)
    print(f"ENTRENANDO MODELO: {nombre_modelo.upper()}")
    print("=" * 72)
    print(
        f"Épocas máx.: {epocas} | Batch: {batch_size} | LR inicial: {learning_rate} "
        f"| Data Augmentation: {data_augmentation} | Semilla: {semilla}"
    )

    train_ds, val_ds, test_ds, info = cargar_datasets(
        modelo=nombre_modelo,
        batch_size=batch_size,
        data_augmentation=data_augmentation,
        semilla=semilla,
    )

    modelo = construir_modelo(
        nombre=nombre_modelo,
        input_shape=(*config.TAMANO_IMAGEN, 3),
        num_clases=info["num_clases"],
        entrenar_base=False,
    )
    modelo = compilar_modelo(modelo, learning_rate=learning_rate)
    params = contar_parametros(modelo)

    print(
        f"Parámetros -> Totales: {params['parametros_totales']:,} "
        f"| Entrenables: {params['parametros_entrenables']:,} "
        f"| Congelados: {params['parametros_no_entrenables']:,}\n"
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.PATIENCE_EARLY_STOPPING,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(ruta_modelo),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.FACTOR_REDUCE_LR,
            patience=config.PATIENCE_REDUCE_LR,
            min_lr=config.MIN_LEARNING_RATE,
            verbose=1,
        ),
    ]

    pesos_clase = None
    if config.USAR_CLASS_WEIGHT:
        clases_unicas = np.arange(info["num_clases"], dtype=np.int32)
        pesos = compute_class_weight(
            class_weight="balanced",
            classes=clases_unicas,
            y=info["y_train"],
        )
        pesos_clase = {int(c): float(p) for c, p in zip(clases_unicas, pesos)}
        resumen_pesos = ", ".join(
            f"{info['id_a_clase'][c]}={p:.3f}" for c, p in pesos_clase.items()
        )
        print(f"Class weights balanceados -> {resumen_pesos}\n")

    inicio = time.perf_counter()
    historia = modelo.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epocas,
        class_weight=pesos_clase,
        callbacks=callbacks,
        verbose=1,
    )
    tiempo_entrenamiento_seg = round(time.perf_counter() - inicio, 2)

    # Guardar historial por época
    df_historial = pd.DataFrame(historia.history)
    df_historial.insert(0, "epoch", range(1, len(df_historial) + 1))
    df_historial.to_csv(ruta_historial, index=False)
    _guardar_curvas(df_historial, nombre_modelo, ruta_curvas_png)

    # Evaluación en el conjunto de Test (con los mejores pesos restaurados)
    print("\nEvaluando mejores pesos en el conjunto de Test...")
    test_loss, test_accuracy = modelo.evaluate(test_ds, verbose=1)
    probabilidades = modelo.predict(test_ds, verbose=0)
    y_pred = np.argmax(probabilidades, axis=1)
    y_true = info["y_test"]
    clases = info["clases"]

    f1_macro = float(f1_score(y_true, y_pred, average="macro"))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted"))
    reporte = classification_report(
        y_true, y_pred, target_names=clases, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(clases))))
    errores_aeo = _analizar_errores_aeo(cm, clases)

    df_cm = pd.DataFrame(cm, index=clases, columns=clases)
    df_cm.to_csv(ruta_cm_csv)
    _guardar_matriz_confusion(cm, clases, nombre_modelo, ruta_cm_png)

    mejor_epoca = int(df_historial["val_loss"].idxmin() + 1)
    metricas = {
        "modelo": nombre_modelo,
        "fecha_entrenamiento": datetime.now().isoformat(timespec="seconds"),
        "estrategia": "desde_cero" if nombre_modelo == "cnn_propia" else "feature_extraction",
        "hiperparametros": {
            "epocas_max": epocas,
            "epocas_ejecutadas": len(df_historial),
            "mejor_epoca_val_loss": mejor_epoca,
            "batch_size": batch_size,
            "learning_rate_inicial": learning_rate,
            "tamano_imagen": list(config.TAMANO_IMAGEN),
            "data_augmentation": data_augmentation,
            "class_weight_balanced": config.USAR_CLASS_WEIGHT,
            "semilla": semilla,
            "patience_early_stopping": config.PATIENCE_EARLY_STOPPING,
            "patience_reduce_lr": config.PATIENCE_REDUCE_LR,
        },
        "dataset": {
            "num_train": info["num_train"],
            "num_val": info["num_val"],
            "num_test": info["num_test"],
            "clases": clases,
        },
        "parametros": params,
        "tiempo_entrenamiento_seg": tiempo_entrenamiento_seg,
        "tiempo_entrenamiento_min": round(tiempo_entrenamiento_seg / 60.0, 2),
        "mejor_val_loss": float(df_historial["val_loss"].min()),
        "mejor_val_accuracy": float(df_historial["val_accuracy"].max()),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "test_f1_macro": f1_macro,
        "test_f1_weighted": f1_weighted,
        "errores_AEO": errores_aeo,
        "matriz_confusion": cm.tolist(),
        "reporte_por_clase": reporte,
    }

    with open(ruta_metricas, "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)

    print("\n" + "-" * 72)
    print(f"RESULTADOS EN TEST — {nombre_modelo.upper()}")
    print("-" * 72)
    print(f"  Test Accuracy : {test_accuracy * 100:.2f}%")
    print(f"  Test F1 Macro : {f1_macro * 100:.2f}%")
    print(f"  Test Loss     : {test_loss:.4f}")
    print(
        f"  Tiempo total  : {tiempo_entrenamiento_seg:.1f} s "
        f"({tiempo_entrenamiento_seg / 60:.2f} min) en {len(df_historial)} épocas"
    )
    print(
        f"  Errores A/E/O : {errores_aeo['total_errores_AEO']} de "
        f"{errores_aeo['total_errores_globales']} errores totales"
    )
    print(f"  Modelo guardado en    : {ruta_modelo}")
    print(f"  Métricas guardadas en : {ruta_metricas}")
    return metricas


def parsear_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena y evalúa los modelos CNN en Keras para vocales LSE."
    )
    parser.add_argument(
        "--modelo",
        type=str,
        required=True,
        choices=[*MODELOS_DISPONIBLES, "todos"],
        help="Modelo a entrenar (`cnn_propia`, `mobilenetv2`, `resnet50` o `todos`).",
    )
    parser.add_argument(
        "--epocas",
        type=int,
        default=config.EPOCAS,
        help=f"Número máximo de épocas (por defecto: {config.EPOCAS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
        help=f"Tamaño de batch (por defecto: {config.BATCH_SIZE}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=config.LEARNING_RATE,
        help=f"Learning rate inicial de Adam (por defecto: {config.LEARNING_RATE}).",
    )
    parser.add_argument(
        "--sin-augmentation",
        action="store_true",
        help="Desactiva el Data Augmentation en el conjunto de entrenamiento.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parsear_argumentos()
    lista_modelos = list(MODELOS_DISPONIBLES) if args.modelo == "todos" else [args.modelo]

    for nombre in lista_modelos:
        entrenar_modelo(
            nombre_modelo=nombre,
            epocas=args.epocas,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            data_augmentation=not args.sin_augmentation,
        )
