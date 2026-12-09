"""Script de entrenamiento y evaluación individual en Keras para los 3 modelos LSE.

Uso desde la raíz del proyecto (con `.venv` activado):
    python src/entrenamiento/entrenar.py --modelo cnn_propia
    python src/entrenamiento/entrenar.py --modelo mobilenetv2
    python src/entrenamiento/entrenar.py --modelo resnet50
    python src/entrenamiento/entrenar.py --modelo todos

Cada entrenamiento crea una versión nueva numerada (v1, v2, v3...) sin
sobrescribir las anteriores (ver `src/versiones.py`):
- `modelos/<modelo>_v<N>.keras`                 (mejor modelo según `val_loss`)
- `resultados/<modelo>_v<N>/historial.csv`      (accuracy, loss y lr por época)
- `resultados/<modelo>_v<N>/metricas.json`      (métricas de test, F1, tiempo, hiperparámetros)
- `resultados/<modelo>_v<N>/matriz_confusion.csv`
- `resultados/<modelo>_v<N>/matriz_confusion.png`
- `resultados/<modelo>_v<N>/curvas.png`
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

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import entrenamiento as cfg  # noqa: E402
from src.entrenamiento.data_pipeline import cargar_datasets  # noqa: E402
from src import versiones  # noqa: E402
from src.entrenamiento.modelos import (  # noqa: E402
    MODELOS_DISPONIBLES,
    compilar_modelo,
    construir_modelo,
    contar_parametros,
)


def _guardar_curvas(df_historial: pd.DataFrame, etiqueta_modelo: str, ruta_png: Path) -> None:
    """Genera y guarda las curvas de Accuracy y Loss (Train vs Validation)."""
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.8))

    ejes[0].plot(df_historial["epoch"], df_historial["accuracy"], label="Train", marker="o")
    ejes[0].plot(df_historial["epoch"], df_historial["val_accuracy"], label="Validation", marker="o")
    ejes[0].set_title(f"{etiqueta_modelo} — Accuracy")
    ejes[0].set_xlabel("Época")
    ejes[0].set_ylabel("Accuracy")
    ejes[0].set_ylim(0, 1.05)
    ejes[0].grid(True, alpha=0.3)
    ejes[0].legend()

    ejes[1].plot(df_historial["epoch"], df_historial["loss"], label="Train", marker="o")
    ejes[1].plot(df_historial["epoch"], df_historial["val_loss"], label="Validation", marker="o")
    ejes[1].set_title(f"{etiqueta_modelo} — Loss")
    ejes[1].set_xlabel("Época")
    ejes[1].set_ylabel("Loss")
    ejes[1].grid(True, alpha=0.3)
    ejes[1].legend()

    fig.suptitle(f"Evolución del entrenamiento: {etiqueta_modelo}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)


def _guardar_matriz_confusion(
    cm: np.ndarray, clases: list[str], etiqueta_modelo: str, ruta_png: Path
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
    ax.set_title(f"Matriz de confusión en Test — {etiqueta_modelo}", fontsize=12, fontweight="bold")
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
    epocas: int = cfg.EPOCAS,
    batch_size: int = cfg.BATCH_SIZE,
    learning_rate: float = cfg.LEARNING_RATE,
    data_augmentation: bool = cfg.USAR_DATA_AUGMENTATION,
    semilla: int = cfg.SEMILLA_ALEATORIA,
) -> dict:
    """Entrena, evalúa en Test y guarda todos los artefactos de un modelo."""
    keras.utils.set_random_seed(semilla)

    version = versiones.siguiente_version(nombre_modelo)
    etiqueta_modelo = versiones.etiqueta(nombre_modelo, version)

    ruta_modelo = versiones.ruta_modelo(nombre_modelo, version)
    carpeta_resultados = versiones.carpeta_resultados(nombre_modelo, version)
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    carpeta_resultados.mkdir(parents=True, exist_ok=True)

    ruta_historial = carpeta_resultados / "historial.csv"
    ruta_metricas = carpeta_resultados / "metricas.json"
    ruta_cm_csv = carpeta_resultados / "matriz_confusion.csv"
    ruta_cm_png = carpeta_resultados / "matriz_confusion.png"
    ruta_curvas_png = carpeta_resultados / "curvas.png"

    print("\n" + "=" * 72)
    print(f"ENTRENANDO MODELO: {etiqueta_modelo.upper()}")
    print(f"Se guardará en: {ruta_modelo.name} y {carpeta_resultados.name}/")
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
        input_shape=(*cfg.TAMANO_IMAGEN, 3),
        num_clases=info["num_clases"],
        entrenar_base=cfg.TL_ENTRENAR_BASE,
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
            monitor=cfg.METRICA_MONITORIZADA,
            patience=cfg.PATIENCE_EARLY_STOPPING,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(ruta_modelo),
            monitor=cfg.METRICA_MONITORIZADA,
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor=cfg.METRICA_MONITORIZADA,
            factor=cfg.FACTOR_REDUCE_LR,
            patience=cfg.PATIENCE_REDUCE_LR,
            min_lr=cfg.MIN_LEARNING_RATE,
            verbose=1,
        ),
    ]

    pesos_clase = None
    if cfg.USAR_CLASS_WEIGHT:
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
    _guardar_curvas(df_historial, etiqueta_modelo, ruta_curvas_png)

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
    _guardar_matriz_confusion(cm, clases, etiqueta_modelo, ruta_cm_png)

    mejor_epoca = int(df_historial["val_loss"].idxmin() + 1)
    metricas = {
        "modelo": nombre_modelo,
        "version": version,
        "fecha_entrenamiento": datetime.now().isoformat(timespec="seconds"),
        "estrategia": "desde_cero" if nombre_modelo == "cnn_propia" else "feature_extraction",
        "hiperparametros": {
            "epocas_max": epocas,
            "epocas_ejecutadas": len(df_historial),
            "mejor_epoca_val_loss": mejor_epoca,
            "batch_size": batch_size,
            "learning_rate_inicial": learning_rate,
            "tamano_imagen": list(cfg.TAMANO_IMAGEN),
            "data_augmentation": data_augmentation,
            "class_weight_balanced": cfg.USAR_CLASS_WEIGHT,
            "semilla": semilla,
            "patience_early_stopping": cfg.PATIENCE_EARLY_STOPPING,
            "patience_reduce_lr": cfg.PATIENCE_REDUCE_LR,
            "factor_reduce_lr": cfg.FACTOR_REDUCE_LR,
            "min_learning_rate": cfg.MIN_LEARNING_RATE,
            "metrica_monitorizada": cfg.METRICA_MONITORIZADA,
            "augmentation": {
                "rotacion": cfg.AUG_ROTACION,
                "zoom": cfg.AUG_ZOOM,
                "traslacion": cfg.AUG_TRASLACION,
                "brillo": cfg.AUG_BRILLO,
                "contraste": cfg.AUG_CONTRASTE,
            },
            "arquitectura": (
                {
                    "bloques": [list(b) for b in cfg.CNN_BLOQUES],
                    "tamano_kernel": cfg.CNN_TAMANO_KERNEL,
                    "tamano_pool": cfg.CNN_TAMANO_POOL,
                    "regularizacion_l2": cfg.CNN_REGULARIZACION_L2,
                    "unidades_densa": cfg.CNN_UNIDADES_DENSA,
                    "dropout_densa": cfg.CNN_DROPOUT_DENSA,
                }
                if nombre_modelo == "cnn_propia"
                else {
                    "pesos": cfg.TL_PESOS,
                    "entrenar_base": cfg.TL_ENTRENAR_BASE,
                    "dropout_cabecera": cfg.TL_DROPOUT_CABECERA,
                }
            ),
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
    print(f"RESULTADOS EN TEST — {etiqueta_modelo.upper()}")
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
        default=cfg.EPOCAS,
        help=f"Número máximo de épocas (por defecto: {cfg.EPOCAS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=cfg.BATCH_SIZE,
        help=f"Tamaño de batch (por defecto: {cfg.BATCH_SIZE}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=cfg.LEARNING_RATE,
        help=f"Learning rate inicial de Adam (por defecto: {cfg.LEARNING_RATE}).",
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
