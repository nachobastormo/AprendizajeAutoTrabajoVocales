"""Script de entrenamiento y evaluación individual en Keras para los 3 modelos LSE.

Uso desde la raíz del proyecto (con `.venv` activado):
    python src/entrenamiento/entrenar.py --modelo cnn_propia
    python src/entrenamiento/entrenar.py --modelo mobilenetv2
    python src/entrenamiento/entrenar.py --modelo resnet50
    python src/entrenamiento/entrenar.py --modelo todos

Cada entrenamiento crea una versión nueva numerada (v1, v2, v3...) sin
sobrescribir las anteriores (ver `src/versiones.py`):
- `modelos/<modelo>_v<N>.keras`                 (mejor modelo según `val_loss`)
- `resultados/entrenamiento/<modelo>_v<N>/`:
  - `historial.csv`          (accuracy, loss y lr por época)
  - `metricas.json`          (métricas de test, F1, tiempo, hiperparámetros)
  - `matriz_confusion.csv` y `matriz_confusion.png`
  - `curvas.png`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import keras
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import cnn_propia as cfg_cnn  # noqa: E402
from config import entrenamiento as cfg  # noqa: E402
from src import graficas, versiones  # noqa: E402
from src.entrenamiento.data_pipeline import CARPETAS_IMAGEN, cargar_datasets, generar_splits  # noqa: E402
from src.entrenamiento.modelos import (  # noqa: E402
    MODELOS_DISPONIBLES,
    compilar_modelo,
    construir_modelo,
    contar_parametros,
)
from src.graficas import plt  # noqa: E402


def parametros_de_version(nombre_modelo: str, version: int) -> dict:
    """Split, imagen y tamaño de una versión, que debe estar registrada antes de entrenarla:
    `cnn_propia` en `config/cnn_propia.py` y mobilenetv2 y resnet50 en `VERSIONES_TL` de
    `config/entrenamiento.py`."""
    if nombre_modelo == "cnn_propia":
        registro, donde = cfg_cnn.EXPERIMENTOS, "config/cnn_propia.py (EXPERIMENTOS)"
    else:
        registro, donde = cfg.VERSIONES_TL, "config/entrenamiento.py (VERSIONES_TL)"
    if version not in registro:
        raise SystemExit(
            f"{nombre_modelo} v{version} no está registrada. Añádela a {donde} "
            "con su descripción, split y tamaño antes de entrenarla."
        )
    return registro[version]


def _elegir_version(nombre_modelo: str, version_forzada: int | None) -> int:
    if version_forzada is None:
        return versiones.siguiente_version(nombre_modelo)
    if (
        version_forzada in versiones.versiones_completas(nombre_modelo)
        or versiones.ruta_modelo(nombre_modelo, version_forzada).exists()
    ):
        raise SystemExit(f"Ya existe {versiones.nombre_versionado(nombre_modelo, version_forzada)}. Elige otro número.")
    return version_forzada


def _cargar_datos(nombre_modelo: str, experimento: dict, batch_size: int, data_augmentation: bool, semilla: int):
    """Genera el reparto si falta y carga los datasets de la versión."""
    imagen = experimento.get("imagen", "original")
    if imagen not in CARPETAS_IMAGEN:
        raise SystemExit(f"Valor de 'imagen' no válido: {imagen}. Usa uno de {list(CARPETAS_IMAGEN)}.")
    generar_splits(
        archivo_salida=experimento["archivo_splits"],
        persona_test=experimento["persona_test"],
        sesiones_test=experimento.get("sesiones_test"),
        archivo_excluidas=experimento.get("excluir_fotos"),
        excluir_sesiones=experimento.get("excluir_sesiones"),
        carpeta_imagenes=CARPETAS_IMAGEN[imagen],
        solo_con_mano=experimento.get("solo_con_mano", False),
    )
    prob_fondo = experimento.get("fondos_aleatorios", 0.0)
    if prob_fondo > 0 and imagen == "sin_fondo":
        raise SystemExit("Las versiones con fondos aleatorios parten de la foto original: usa imagen 'original' o 'gris_clahe'.")
    if prob_fondo > 0:
        print(f"Train compuesto -> fondos aleatorios: {prob_fondo}")
    tamano = experimento["tamano"]
    return cargar_datasets(
        modelo=nombre_modelo,
        archivo_splits=experimento["archivo_splits"],
        tamano_imagen=(tamano, tamano),
        batch_size=batch_size,
        semilla=semilla,
        data_augmentation=data_augmentation,
        prob_fondo=prob_fondo,
        gris_clahe_entrada=imagen == "gris_clahe",
    )


def _callbacks(monitor: str, ruta_modelo: Path) -> list:
    # Keras solo deduce la dirección para "loss"/"val_loss" y las métricas que conoce.
    modo = "min" if monitor.endswith("loss") else "auto"
    return [
        keras.callbacks.EarlyStopping(
            monitor=monitor, mode=modo, patience=cfg.PATIENCE_EARLY_STOPPING, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(ruta_modelo), monitor=monitor, mode=modo, save_best_only=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            mode=modo,
            factor=cfg.FACTOR_REDUCE_LR,
            patience=cfg.PATIENCE_REDUCE_LR,
            min_lr=cfg.MIN_LEARNING_RATE,
            verbose=1,
        ),
    ]


def _pesos_clase(info: dict) -> dict[int, float] | None:
    """`class_weight` balanceado; con Train compuesto los pesos ya van en el dataset."""
    if info["num_fondos"] is not None:
        print("Clases compensadas con pesos por muestra dentro del dataset.\n")
        return None
    if not cfg.USAR_CLASS_WEIGHT:
        return None
    clases = np.arange(info["num_clases"])
    pesos = compute_class_weight(class_weight="balanced", classes=clases, y=info["y_train"])
    pesos_clase = {int(c): float(p) for c, p in zip(clases, pesos)}
    print("Class weights balanceados -> " + ", ".join(f"{info['clases'][c]}={p:.3f}" for c, p in pesos_clase.items()) + "\n")
    return pesos_clase


def _guardar_curvas(df_historial: pd.DataFrame, etiqueta_modelo: str, ruta_png: Path) -> None:
    h = df_historial.set_index("epoch")
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.8))
    graficas.curvas(ejes[0], {"Train": h["accuracy"], "Validation": h["val_accuracy"]},
                    f"{etiqueta_modelo} — Accuracy", "Accuracy", (0, 1.05))
    graficas.curvas(ejes[1], {"Train": h["loss"], "Validation": h["val_loss"]},
                    f"{etiqueta_modelo} — Loss", "Loss")
    graficas.guardar(fig, ruta_png, f"Evolución del entrenamiento: {etiqueta_modelo}")


def _errores_aeo(cm: np.ndarray, clases: list[str]) -> dict[str, int]:
    """Confusiones entre las vocales parecidas A, E y O, y errores totales."""
    i = {c: idx for idx, c in enumerate(clases)}
    errores = {
        f"{real}_como_{pred}": int(cm[i[real], i[pred]])
        for real, pred in [("A", "E"), ("E", "A"), ("A", "O"), ("O", "A"), ("E", "O"), ("O", "E")]
    }
    errores["total_errores_AEO"] = sum(errores.values())
    errores["total_errores_globales"] = int(cm.sum() - np.trace(cm))
    return errores


def _evaluar_test(modelo: keras.Model, test_ds, info: dict, carpeta: Path, etiqueta_modelo: str) -> dict:
    """Evalúa en Test y guarda la matriz de confusión (CSV y PNG)."""
    print("\nEvaluando mejores pesos en el conjunto de Test...")
    test_loss, test_accuracy = modelo.evaluate(test_ds, verbose=1)
    y_pred = np.argmax(modelo.predict(test_ds, verbose=0), axis=1)
    y_true, clases = info["y_test"], info["clases"]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(clases))))

    pd.DataFrame(cm, index=clases, columns=clases).to_csv(carpeta / "matriz_confusion.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    graficas.matriz_confusion(ax, cm, clases, f"Matriz de confusión en Test — {etiqueta_modelo}", porcentajes=True)
    graficas.guardar(fig, carpeta / "matriz_confusion.png")

    return {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "test_f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "test_f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "errores_AEO": _errores_aeo(cm, clases),
        "matriz_confusion": cm.tolist(),
        "reporte_por_clase": classification_report(
            y_true, y_pred, target_names=clases, output_dict=True, zero_division=0
        ),
    }


def _hiperparametros(
    nombre_modelo: str, experimento: dict, info: dict, df_historial: pd.DataFrame, epocas: int,
    batch_size: int, learning_rate: float, data_augmentation: bool, semilla: int, monitor: str,
) -> dict:
    tamano = experimento["tamano"]
    return {
        "epocas_max": epocas,
        "epocas_ejecutadas": len(df_historial),
        "mejor_epoca_val_loss": int(df_historial["val_loss"].idxmin() + 1),
        "batch_size": batch_size,
        "learning_rate_inicial": learning_rate,
        "tamano_imagen": [tamano, tamano],
        "split": {
            "archivo": experimento["archivo_splits"],
            "persona_test": experimento["persona_test"],
            "sesiones_test": experimento.get("sesiones_test"),
        },
        "imagen": experimento.get("imagen", "original"),
        "solo_con_mano": experimento.get("solo_con_mano", False),
        "fotos_excluidas": experimento.get("excluir_fotos"),
        "sesiones_excluidas": experimento.get("excluir_sesiones"),
        "fondos_aleatorios": experimento.get("fondos_aleatorios", 0.0),
        "num_fondos": info["num_fondos"],
        "data_augmentation": data_augmentation,
        "class_weight_balanced": cfg.USAR_CLASS_WEIGHT,
        "semilla": semilla,
        "patience_early_stopping": cfg.PATIENCE_EARLY_STOPPING,
        "patience_reduce_lr": cfg.PATIENCE_REDUCE_LR,
        "factor_reduce_lr": cfg.FACTOR_REDUCE_LR,
        "min_learning_rate": cfg.MIN_LEARNING_RATE,
        "metrica_monitorizada": monitor,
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
    }


def entrenar_modelo(
    nombre_modelo: str,
    epocas: int | None = None,
    batch_size: int = cfg.BATCH_SIZE,
    learning_rate: float = cfg.LEARNING_RATE,
    data_augmentation: bool = cfg.USAR_DATA_AUGMENTATION,
    semilla: int = cfg.SEMILLA_ALEATORIA,
    version_forzada: int | None = None,
) -> dict:
    """Entrena, evalúa en Test y guarda todos los artefactos de un modelo.

    `version_forzada` entrena un número concreto registrado en `config/cnn_propia.py` (o en
    `VERSIONES_TL`). Nunca sobrescribe una versión que ya exista.
    Sin `epocas`, se usan las del registro de la versión o, si no tiene, `cfg.EPOCAS`.
    """
    keras.utils.set_random_seed(semilla)
    version = _elegir_version(nombre_modelo, version_forzada)
    etiqueta_modelo = versiones.etiqueta(nombre_modelo, version)
    experimento = parametros_de_version(nombre_modelo, version)
    if epocas is None:
        epocas = experimento.get("epocas", cfg.EPOCAS)
    tamano = experimento["tamano"]

    ruta_modelo = versiones.ruta_modelo(nombre_modelo, version)
    carpeta = versiones.carpeta_resultados(nombre_modelo, version)
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    carpeta.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72)
    print(f"ENTRENANDO MODELO: {etiqueta_modelo.upper()}")
    print(f"Se guardará en: {ruta_modelo.name} y {carpeta.name}/")
    print("=" * 72)
    print(
        f"Épocas máx.: {epocas} | Batch: {batch_size} | LR inicial: {learning_rate} "
        f"| Data Augmentation: {data_augmentation} | Semilla: {semilla}"
    )
    print(
        f"Imagen: {experimento.get('imagen', 'original')} a {tamano}x{tamano} "
        f"| Split: {experimento['archivo_splits']} | Test: "
        f"{experimento['persona_test'] or ', '.join(experimento.get('sesiones_test') or []) or 'fotos al azar'}"
    )
    train_ds, val_ds, test_ds, info = _cargar_datos(nombre_modelo, experimento, batch_size, data_augmentation, semilla)

    modelo = construir_modelo(
        nombre=nombre_modelo,
        input_shape=(tamano, tamano, 3),
        num_clases=info["num_clases"],
        entrenar_base=cfg.TL_ENTRENAR_BASE,
    )
    modelo = compilar_modelo(modelo, learning_rate=learning_rate)
    params = contar_parametros(modelo)
    monitor = cfg.METRICA_MONITORIZADA
    print(
        f"Parámetros -> Totales: {params['parametros_totales']:,} "
        f"| Entrenables: {params['parametros_entrenables']:,} "
        f"| Congelados: {params['parametros_no_entrenables']:,}\n"
    )

    inicio = time.perf_counter()
    historia = modelo.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epocas,
        class_weight=_pesos_clase(info),
        callbacks=_callbacks(monitor, ruta_modelo),
        verbose=1,
    )
    tiempo_seg = round(time.perf_counter() - inicio, 2)

    df_historial = pd.DataFrame(historia.history)
    df_historial.insert(0, "epoch", range(1, len(df_historial) + 1))
    df_historial.to_csv(carpeta / "historial.csv", index=False)
    _guardar_curvas(df_historial, etiqueta_modelo, carpeta / "curvas.png")

    test = _evaluar_test(modelo, test_ds, info, carpeta, etiqueta_modelo)
    metricas = {
        "modelo": nombre_modelo,
        "version": version,
        "fecha_entrenamiento": datetime.now().isoformat(timespec="seconds"),
        "estrategia": "desde_cero" if nombre_modelo == "cnn_propia" else "feature_extraction",
        "descripcion": experimento["descripcion"],
        "hiperparametros": _hiperparametros(
            nombre_modelo, experimento, info, df_historial, epocas,
            batch_size, learning_rate, data_augmentation, semilla, monitor,
        ),
        "dataset": {
            "num_train": info["num_train"],
            "num_val": info["num_val"],
            "num_test": info["num_test"],
            "clases": info["clases"],
        },
        "parametros": params,
        "tiempo_entrenamiento_seg": tiempo_seg,
        "tiempo_entrenamiento_min": round(tiempo_seg / 60.0, 2),
        "mejor_val_loss": float(df_historial["val_loss"].min()),
        "mejor_val_accuracy": float(df_historial["val_accuracy"].max()),
        **test,
    }
    ruta_metricas = carpeta / "metricas.json"
    with open(ruta_metricas, "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)

    errores = metricas["errores_AEO"]
    print("\n" + "-" * 72)
    print(f"RESULTADOS EN TEST — {etiqueta_modelo.upper()}")
    print("-" * 72)
    print(f"  Test Accuracy : {metricas['test_accuracy'] * 100:.2f}%")
    print(f"  Test F1 Macro : {metricas['test_f1_macro'] * 100:.2f}%")
    print(f"  Test Loss     : {metricas['test_loss']:.4f}")
    print(f"  Tiempo total  : {tiempo_seg:.1f} s ({tiempo_seg / 60:.2f} min) en {len(df_historial)} épocas")
    print(f"  Errores A/E/O : {errores['total_errores_AEO']} de {errores['total_errores_globales']} errores totales")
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
        default=None,
        help=f"Número máximo de épocas (por defecto: las del registro de la versión, o {cfg.EPOCAS}).",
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
        "--version-forzada",
        type=int,
        default=None,
        help="Número de la versión a entrenar, registrada en config/cnn_propia.py o en VERSIONES_TL.",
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
            version_forzada=args.version_forzada,
        )
