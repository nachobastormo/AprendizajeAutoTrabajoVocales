# Contexto del Proyecto: P3 - Reconocimiento de Vocales en Lengua de Signos Española (LSE)

## 1. Objetivo del proyecto y estado actual general
* **Objetivo:** Diseñar, implementar, entrenar y evaluar redes neuronales convolucionales (CNN) en **Keras** capaces de clasificar las 5 vocales (**A, E, I, O, U**) en Lengua de Signos Española a partir de imágenes de manos.
* **Requisito clave:** Implementar y comparar al menos **3 modelos distintos**, justificando todas las decisiones técnicas para la memoria final (la evaluación y justificación tienen un peso alto en la rúbrica).
* **Estado actual:** **Entrenamiento, evaluación comparativa y gráficas completados** sobre el dataset limpio de **8.200 imágenes con variabilidad** (`224x224`, recorte ROI de la mano, originales + `_flip`):
  * `A/`: 1.600 imágenes (800 originales + 800 `_flip`)
  * `E/`: 1.800 imágenes (900 originales + 900 `_flip`)
  * `I/`: 1.600 imágenes (800 originales + 800 `_flip`)
  * `O/`: 1.600 imágenes (800 originales + 800 `_flip`)
  * `U/`: 1.600 imágenes (800 originales + 800 `_flip`)
* **División fija y sin fuga de datos (`metadata/splits.csv`, `seed=42`):**
  * **Train:** 5.740 imágenes (70.00%) | **Validation:** 1.230 imágenes (15.00%) | **Test:** 1.230 imágenes (15.00%).
  * Estratificada conjuntamente por `etiqueta + usuario`, agrupando cada imagen original con su copia `_flip` en el mismo conjunto para evitar *data leakage*.
* Listo para probar la **demo en tiempo real con webcam** (`src/demo_webcam.py`) y redactar la memoria final.

## 2. Arquitectura y estructura de archivos relevantes
* `main.py`, `config.py` — Sistema de captura automática con OpenCV/MediaPipe y configuración centralizada (incluyendo hiperparámetros comunes de entrenamiento).
* `src/`:
  * Captura y dataset: `hand_detector.py`, `capture_manager.py`, `video_manager.py`, `invertir_dataset.py`.
  * Entrenamiento y evaluación en Keras: `data_pipeline.py`, `modelos.py`, `entrenar.py`, `evaluar.py`.
  * Demo en tiempo real: `demo_webcam.py` (cambio en vivo entre los 3 modelos con teclas `1`, `2`, `3`).
* `dataset/` — 8.200 imágenes organizadas en `A/`, `E/`, `I/`, `O/`, `U/`.
* `metadata/etiquetas.csv` y `metadata/splits.csv` — Etiquetas y partición reproducible Train/Val/Test.
* `modelos/` — Pesos guardados en formato nativo Keras: `cnn_propia.keras`, `mobilenetv2.keras`, `resnet50.keras`.
* `resultados/` — Historiales, métricas JSON, matrices de confusión individuales, `comparativa_modelos.csv` y gráficas comparativas (`comparativa_curvas.png`, `comparativa_metricas.png`, `comparativa_matrices_confusion.png`).

## 3. Decisiones técnicas importantes (y el porqué)
* **Framework:** Keras (`keras==3.12.4` sobre `tensorflow==2.18.1`, Python `3.10.11`), garantizando compatibilidad total con `numpy==1.26.4` y `mediapipe==0.10.21`.
* **Comparativa justa:** Los 3 modelos se entrenaron con exactamente la misma división (`metadata/splits.csv`), tamaño `224x224`, `batch_size=32`, `Adam(lr=1e-3)`, `SparseCategoricalCrossentropy`, Data Augmentation suave idéntico (sin `RandomFlip`), 20 épocas máximas, `EarlyStopping(patience=5, restore_best_weights=True)`, `ModelCheckpoint` y `ReduceLROnPlateau(patience=3, factor=0.5)`, aplicando el `preprocess_input` específico de cada arquitectura.
* **Estrategia de Transfer Learning:** *Feature Extraction* (base preentrenada congelada con pesos `imagenet` + `GlobalAveragePooling2D` + `Dropout(0.3)` + `Dense(5, softmax)`). Dado el excelente rendimiento alcanzado en Test, **no ha sido necesario aplicar Fine-Tuning**.

## 4. Resultados experimentales en Test (1.230 imágenes)

| Modelo | Estrategia | Test Accuracy | Test F1 Macro | Test Loss | Errores totales | Errores en A/E/O | Parámetros totales (entrenables) | Tiempo entrenamiento (CPU) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn_propia`** | Desde cero (`Sequential`) | **94.88%** | **94.89%** | 0.1588 | 63 | 19 | 423.397 (422.437) | 44.19 min |
| **`mobilenetv2`** | Transfer Learning (FE) | **98.86%** | **98.88%** | 0.0473 | 14 | 8 | 2.264.389 (6.405) | 14.68 min |
| **`resnet50`** | Transfer Learning (FE) | **99.51%** | **99.53%** | 0.0161 | 6 | 2 | 23.597.957 (10.245) | 38.59 min |

### Desglose de errores en vocales similares (A, E, O)
* **`cnn_propia`:** 19 errores entre A/E/O de 63 totales (`E->A: 8`, `E->O: 6`, `O->A: 3`, `A->O: 2`).
* **`mobilenetv2`:** 8 errores entre A/E/O de 14 totales (`E->O: 5`, `A->E: 3`).
* **`resnet50`:** 2 errores entre A/E/O de 6 totales (`E->A: 1`, `E->O: 1`).

### Conclusión clave para la memoria
* **`ResNet50`** obtiene la **mayor precisión absoluta (99.51% Accuracy / 99.53% F1 Macro)** y reduce casi a cero las confusiones entre A, E y O (solo 2 errores en 1.230 muestras), demostrando el valor de las conexiones residuales incluso en modo *Feature Extraction*.
* **`MobileNetV2`** ofrece la **mejor relación precisión/eficiencia**: **98.86% Accuracy** con ~10x menos parámetros que ResNet50 (2.26M vs 23.6M), menos de la mitad de tiempo de entrenamiento (14.68 min) y más del doble de velocidad en inferencia, siendo la opción ideal para despliegue en tiempo real o dispositivos móviles.
* **`CNN Propia`** logra un sólido **94.88%** como *baseline* desde cero con solo 423k parámetros, justificando claramente el salto cualitativo que aporta el *Transfer Learning*.

## 5. Verificación técnica y estado de sincronización (cambio de equipo)
* **Entorno validado (Python `3.10.11`):** `keras==3.12.4`, `tensorflow==2.18.1`, `numpy==1.26.4`, `opencv-python==4.11.0.86`, `mediapipe==0.10.21`, `scikit-learn==1.7.2`, `pandas==2.3.3`, `matplotlib==3.10.9`, `seaborn==0.13.2` (`pip check` sin conflictos).
  * *Nota importante:* mantener `tensorflow==2.18.1` (no subir a 2.22+) para preservar compatibilidad con `numpy==1.26.4` y `protobuf<5` exigidos por `mediapipe==0.10.21`.
* **Demo webcam (`src/demo_webcam.py`) verificada:** carga correcta de los 3 `.keras` con *warmup* y preprocesamiento idéntico a `data_pipeline.py`. Tiempos medidos en inferencia CPU sobre imagen de prueba:
  * `[1] CNN Propia`: ~16 ms | `[2] MobileNetV2`: ~100 ms | `[3] ResNet50`: ~159 ms.
  * Controles: `1`/`2`/`3` (cambiar modelo en vivo), `M` (alternar ROI fijo vs. MediaPipe automático), `Q`/`Esc` (salir).
* **Pendiente al continuar desde el portátil de casa:**
  1. Hacer `git pull` y actualizar el `.venv` local con `pip install -r requirements.txt` (necesario porque antes solo tenía las dependencias de captura).
  2. Ejecutar `python src/demo_webcam.py` para probar los 3 modelos en directo con la webcam (comparando modo ROI fijo y modo MediaPipe `M`, especialmente con **A, E y O**).
  3. Redactar la memoria final integrando `resultados/comparativa_modelos.csv` y las gráficas de `resultados/`.
