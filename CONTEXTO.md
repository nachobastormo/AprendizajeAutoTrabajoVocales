# Contexto del Proyecto: P3 - Reconocimiento de Vocales en Lengua de Signos Española (LSE)

## 1. Objetivo del proyecto y estado actual general
* **Objetivo:** Diseñar, implementar, entrenar y evaluar redes neuronales convolucionales (CNN) en **Keras** capaces de clasificar las 5 vocales (**A, E, I, O, U**) en Lengua de Signos Española a partir de imágenes de manos.
* **Requisito clave:** Implementar y comparar al menos **3 modelos distintos** bajo **igualdad total de condiciones**, justificando todas las decisiones técnicas para la memoria final.
* **Dataset limpio (`dataset/`, 8.200 imágenes `224x224`, recorte ROI MediaPipe, originales + `_flip`):**
  * `A/`: 1.600 | `E/`: 1.800 | `I/`: 1.600 | `O/`: 1.600 | `U/`: 1.600.
  * **División fija sin fuga de datos (`metadata/splits.csv`, `seed=42`):** Train 5.740 (70%) | Val 1.230 (15%) | Test 1.230 (15%), estratificada por `etiqueta + usuario` y agrupando cada original con su `_flip`.
* **Estado actual (cambio de equipo -> PC de la universidad):**
  * Ya se realizó una **1ª iteración completa (v1)** de entrenamiento, evaluación y prueba en webcam real (`src/demo_webcam.py`).
  * En las pruebas en directo con webcam, **`MobileNetV2`** fue el mejor modelo en fluidez/precisión real, pero **`cnn_propia` mostró sensibilidad al cambio de luz/fondo (*domain shift*)** (tendía a predecir `E` con frecuencia en directo pese a tener 94.88% en Test).
  * **Código ya actualizado y verificado para la 2ª iteración (v2)** — pendiente únicamente de **reentrenar los 3 modelos en el PC de la universidad** con las nuevas condiciones comunes y regenerar la evaluación comparativa.

## 2. Arquitectura y estructura de archivos relevantes
* `main.py`, `config.py` — Sistema de captura automática con OpenCV/MediaPipe y configuración centralizada (`EPOCAS = 30`, `PATIENCE_EARLY_STOPPING = 6`, `USAR_CLASS_WEIGHT = True`).
* `src/`:
  * Captura y dataset: `hand_detector.py`, `capture_manager.py`, `video_manager.py`, `invertir_dataset.py`.
  * Entrenamiento y evaluación en Keras: `data_pipeline.py`, `modelos.py`, `entrenar.py`, `evaluar.py`.
  * Demo en tiempo real optimizada: `demo_webcam.py` (ROI automático MediaPipe por defecto, inferencia compilada con `@tf.function`, hilo asíncrono sin bloqueos de cámara/teclado y carga bajo demanda con teclas `1`, `2`, `3`).
* `modelos/` — Actualmente contiene los pesos de la iteración v1 (`cnn_propia.keras`, `mobilenetv2.keras`, `resnet50.keras`); se sobrescribirán al reentrenar v2.
* `resultados/` — Resultados y gráficas actuales de v1; se regenerarán con `src/evaluar.py` tras el reentrenamiento v2.

## 3. Decisiones técnicas y mejoras aplicadas para la iteración v2 (igualdad entre los 3 modelos)
* **Framework:** Keras (`keras==3.12.4` sobre `tensorflow==2.18.1`, Python `3.10.11`), compatible con `numpy==1.26.4` y `mediapipe==0.10.21`.
* **Mejoras comunes aplicadas por igual a los 3 modelos (`cnn_propia`, `mobilenetv2`, `resnet50`):**
  1. **Data Augmentation orientado a webcam en directo (`src/data_pipeline.py`):** se mantiene rotación (`0.08`), zoom (`±10%`) y traslación (`6%`) sin `RandomFlip`, y se añade **`RandomBrightness(0.20, value_range=(0, 255))`** + **`RandomContrast(0.20)`** antes del `preprocess_input` específico de cada modelo.
  2. **Balanceo automático de clases (`class_weight="balanced"` en `src/entrenar.py`):** compensa exactamente las 200 imágenes extra de `E` (`A/I/O/U = 1.025`, `E = 0.9111`).
  3. **Presupuesto de entrenamiento unificado (`config.py`):** `EPOCAS = 30`, `EarlyStopping(patience=6, restore_best_weights=True)`, `ReduceLROnPlateau(patience=3, factor=0.5)`, `ModelCheckpoint`, `batch_size=32`, `Adam(lr=1e-3)`.
* **Mejora de arquitectura en `cnn_propia` (`src/modelos.py`):**
  * Pasa de 1 a **doble `Conv2D` en los bloques 3 y 4** (`32 -> 64 -> 128x2 -> 256x2`), regularización **`L2(1e-4)`**, **`SpatialDropout2D(0.15)`** en bloques profundos y **`Dropout(0.4)`** en la cabecera densa (`128` neuronas).
  * Parámetros verificados: **1.162.213 totales (1.160.485 entrenables)** frente a 2.264.389 de `MobileNetV2` (6.405 entrenables) y 23.597.957 de `ResNet50` (10.245 entrenables).
* **Optimización de `src/demo_webcam.py`:** inferencia compilada con `@tf.function` (~18.1 ms en MobileNetV2 CPU en portátil), hilo asíncrono en segundo plano, ROI MediaPipe por defecto y carga bajo demanda al pulsar `1`/`2`/`3`.

## 4. Resultados de referencia de la iteración v1 (Test: 1.230 imágenes)

| Modelo (v1) | Estrategia | Test Accuracy | Test F1 Macro | Test Loss | Errores totales | Errores en A/E/O | Parámetros totales | Tiempo (CPU) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn_propia` (v1)** | Desde cero (`Sequential`) | **94.88%** | **94.89%** | 0.1588 | 63 | 19 | 423.397 | 44.19 min |
| **`mobilenetv2` (v1)** | Transfer Learning (FE) | **98.86%** | **98.88%** | 0.0473 | 14 | 8 | 2.264.389 | 14.68 min |
| **`resnet50` (v1)** | Transfer Learning (FE) | **99.51%** | **99.53%** | 0.0161 | 6 | 2 | 23.597.957 | 38.59 min |

*(Nota: guardar esta comparativa v1 vs v2 es muy útil para la memoria del proyecto al justificar cómo las pruebas reales en webcam motivaron la mejora del Data Augmentation lumínico, `class_weight` y la arquitectura de `cnn_propia`).*

## 5. Próximos pasos inmediatos en el PC de la universidad
1. Actualizar el repositorio local:
   ```powershell
   git pull
   ```
2. Reentrenar los **3 modelos** bajo las nuevas condiciones idénticas (v2):
   ```powershell
   .\.venv\Scripts\python.exe src\entrenar.py --modelo todos
   ```
   *(También se pueden lanzar uno a uno: `--modelo cnn_propia`, `--modelo mobilenetv2`, `--modelo resnet50`).*
3. Regenerar las gráficas y tabla comparativa final en `resultados/`:
   ```powershell
   .\.venv\Scripts\python.exe src\evaluar.py
   ```
4. Actualizar la sección de resultados de `CONTEXTO.md` con las métricas v2 y subir todo a GitHub (`git add modelos/ resultados/ CONTEXTO.md`, `git commit`, `git push`) para probar la demo mejorada en el portátil con webcam.
