# Contexto del Proyecto: P3 - Reconocimiento de Vocales en Lengua de Signos Española (LSE)

## 1. Objetivo del proyecto y estado actual general
* **Objetivo:** Diseñar, implementar, entrenar y evaluar redes neuronales convolucionales (CNN) en **Keras** capaces de clasificar las 5 vocales (**A, E, I, O, U**) en Lengua de Signos Española a partir de imágenes de manos.
* **Requisito clave:** Implementar y comparar al menos **3 modelos distintos** bajo **igualdad total de condiciones**, justificando todas las decisiones técnicas para la memoria final.
* **Dataset limpio (`dataset/`, 8.200 imágenes `224x224`, recorte ROI MediaPipe, originales + `_flip`):**
  * `A/`: 1.600 | `E/`: 1.800 | `I/`: 1.600 | `O/`: 1.600 | `U/`: 1.600.
  * **División fija sin fuga de datos (`metadata/splits.csv`, `seed=42`):** Train 5.740 (70%) | Val 1.230 (15%) | Test 1.230 (15%), estratificada por `etiqueta + usuario` y agrupando cada original con su `_flip`.
* **Estado actual (iteración v2 completada y subida a GitHub):**
  * Se han completado los **3 entrenamientos v2**, la **evaluación comparativa** (`src/evaluacion/evaluar.py`) y todas las gráficas finales en `resultados/`.
  * Los 3 modelos mejoraron claramente respecto a v1: **`cnn_propia`** dio un salto enorme de `94.88%` a **`99.51%`**, **`mobilenetv2`** subió a **`99.02%`** y **`resnet50`** alcanzó **`99.84%`** con **0 errores entre A, E y O**.
  * Listo para hacer `git pull` en el portátil de casa, probar los modelos v2 en directo con `src/evaluacion/demo_webcam.py` y redactar la memoria final.

## 2. Arquitectura y estructura de archivos relevantes
* `main.py` — Sistema de captura automática con OpenCV/MediaPipe.
* `config/` — Configuración separada por fases: `captura.py` (cámara, MediaPipe, ROI, `USUARIO`) y `entrenamiento.py` (todos los hiperparámetros, augmentation y arquitecturas; `EPOCAS = 30`, `PATIENCE_EARLY_STOPPING = 6`, `USAR_CLASS_WEIGHT = True`).
* `src/`:
  * `captura/` — Captura y dataset: `hand_detector.py`, `capture_manager.py`, `video_manager.py`, `invertir_dataset.py`.
  * `entrenamiento/` — Entrenamiento en Keras: `data_pipeline.py`, `modelos.py`, `entrenar.py`.
  * `evaluacion/` — Comparativa (`evaluar.py`) y demo en tiempo real optimizada: `demo_webcam.py` (ROI automático MediaPipe por defecto, inferencia compilada con `@tf.function`, hilo asíncrono sin bloqueos de cámara/teclado y carga bajo demanda con teclas `1`, `2`, `3`).
* `modelos/` — Pesos finales de la iteración **v2**: `cnn_propia.keras` (14,0 MB), `mobilenetv2.keras` (9,7 MB), `resnet50.keras` (95,1 MB).
* `resultados/` — Una carpeta por modelo (`cnn_propia/`, `mobilenetv2/`, `resnet50/`) con `metricas.json`, `historial.csv`, `curvas.png` y `matriz_confusion.csv/.png`, y la comparativa final **v2** en `comparativa/` (`comparativa_modelos.csv`, `curvas.png`, `metricas.png`, `matrices_confusion.png`).

## 3. Decisiones técnicas y mejoras aplicadas en la iteración v2 (igualdad entre los 3 modelos)
* **Framework:** Keras (`keras==3.12.4` sobre `tensorflow==2.18.1`, Python `3.10.11`), compatible con `numpy==1.26.4` y `mediapipe==0.10.21`.
* **Motivación tras pruebas en webcam de v1:** en directo, `MobileNetV2` fue el más estable y fluido, mientras que `cnn_propia` (v1) mostraba sensibilidad al cambio de luz/fondo (*domain shift*) y sesgo hacia `E`.
* **Mejoras comunes aplicadas por igual a los 3 modelos (`cnn_propia`, `mobilenetv2`, `resnet50`):**
  1. **Data Augmentation orientado a webcam (`src/entrenamiento/data_pipeline.py`):** rotación (`0.08`), zoom (`±10%`), traslación (`6%`) sin `RandomFlip`, añadiendo **`RandomBrightness(0.20, value_range=(0, 255))`** + **`RandomContrast(0.20)`** antes del `preprocess_input` específico de cada arquitectura.
  2. **Balanceo automático de clases (`class_weight="balanced"` en `src/entrenamiento/entrenar.py`):** compensa las 200 imágenes extra de `E` (`A/I/O/U = 1.025`, `E = 0.9111`).
  3. **Presupuesto de entrenamiento unificado (`config/entrenamiento.py`):** `EPOCAS = 30`, `EarlyStopping(patience=6, restore_best_weights=True)`, `ReduceLROnPlateau(patience=3, factor=0.5)`, `ModelCheckpoint`, `batch_size=32`, `Adam(lr=1e-3)`.
* **Mejora de arquitectura en `cnn_propia` (`src/entrenamiento/modelos.py`):**
  * Doble `Conv2D` en bloques 3 y 4 (`32 -> 64 -> 128x2 -> 256x2`), regularización **`L2(1e-4)`**, **`SpatialDropout2D(0.15)`** y **`Dropout(0.4)`** en la cabecera densa (`128` neuronas).
  * Parámetros: **1.162.213 totales (1.160.485 entrenables)** frente a 2.264.389 de `MobileNetV2` (6.405 entrenables) y 23.597.957 de `ResNet50` (10.245 entrenables).

## 4. Resultados experimentales en Test (1.230 imágenes): v2 vs v1

### Resultados finales — Iteración v2 (actuales en `modelos/` y `resultados/`)

| Modelo (v2) | Estrategia | Test Accuracy | Test F1 Macro | Test Loss | Errores totales | Errores en A/E/O | Parámetros totales (entrenables) | Tiempo (CPU, 30 ép.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn_propia` (v2)** | Desde cero (`Sequential`) | **99.51%** | **99.52%** | 0.1154 | 6 | 2 | 1.162.213 (1.160.485) | 91.71 min |
| **`mobilenetv2` (v2)** | Transfer Learning (FE) | **99.02%** | **99.03%** | 0.0371 | 12 | 5 | 2.264.389 (6.405) | 22.84 min |
| **`resnet50` (v2)** | Transfer Learning (FE) | **99.84%** | **99.84%** | 0.0109 | 2 | 0 | 23.597.957 (10.245) | 58.36 min |

* **Desglose de errores A/E/O en v2:**
  * `cnn_propia`: 2 errores entre A/E/O de 6 totales (`E->O: 2`).
  * `mobilenetv2`: 5 errores entre A/E/O de 12 totales (`E->O: 3`, `A->E: 2`).
  * `resnet50`: **0 errores entre A/E/O** de solo 2 errores totales en 1.230 muestras.

### Resultados de referencia — Iteración v1 (para comparativa en la memoria)

| Modelo (v1) | Estrategia | Test Accuracy | Test F1 Macro | Test Loss | Errores totales | Errores en A/E/O | Parámetros totales | Tiempo (CPU, 20 ép.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn_propia` (v1)** | Desde cero (`Sequential`) | 94.88% | 94.89% | 0.1588 | 63 | 19 | 423.397 | 44.19 min |
| **`mobilenetv2` (v1)** | Transfer Learning (FE) | 98.86% | 98.88% | 0.0473 | 14 | 8 | 2.264.389 | 14.68 min |
| **`resnet50` (v1)** | Transfer Learning (FE) | 99.51% | 99.53% | 0.0161 | 6 | 2 | 23.597.957 | 38.59 min |

### Conclusiones clave para la memoria
* **Impacto validado de v2:** El augmentation lumínico, `class_weight="balanced"` y el rediseño de `cnn_propia` elevaron su precisión en Test en **+4,63 puntos** (de 94.88% a 99.51%, reduciendo sus errores de 63 a 6) y mejoraron también los dos modelos de *Transfer Learning*.
* **`ResNet50` (v2)** logra la máxima precisión absoluta (**99.84%**, solo 2 errores en Test y **0 confusiones entre A/E/O**).
* **`MobileNetV2` (v2)** ofrece el mejor compromiso velocidad/precisión (**99.02%**, 4x más rápida de entrenar que `cnn_propia` y ~2.5x que `resnet50`, ~18 ms en inferencia compilada con `@tf.function`).
* **`CNN Propia` (v2)** demuestra que una arquitectura diseñada a medida desde cero con regularización adecuada puede igualar o superar modelos preentrenados en un dominio específico (`99.51%` con la mitad de parámetros que `MobileNetV2`), a costa de mayor tiempo de entrenamiento desde cero.

## 5. Próximos pasos inmediatos en el portátil de casa
1. Sincronizar los pesos y gráficas finales de v2:
   ```powershell
   git pull
   ```
2. Activar `.venv` y probar la demo en directo con webcam comprobando especialmente la mejora de `cnn_propia` en vivo:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   python src/evaluacion/demo_webcam.py
   ```
3. Redactar la memoria final integrando las tablas v1 vs v2 y las gráficas de `resultados/`.
