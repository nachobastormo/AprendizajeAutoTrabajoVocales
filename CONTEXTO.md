# Contexto del Proyecto: P3 - Reconocimiento de Vocales en Lengua de Signos Española (LSE)

## 1. Objetivo del proyecto y estado actual general
* **Objetivo:** Diseñar, implementar, entrenar y evaluar redes neuronales convolucionales (CNN) en **Keras** capaces de clasificar las 5 vocales (**A, E, I, O, U**) en Lengua de Signos Española a partir de imágenes de manos.
* **Requisito clave:** Implementar y comparar al menos **3 modelos distintos** bajo **igualdad total de condiciones**, justificando todas las decisiones técnicas para la memoria final.
* **Dataset limpio (`dataset/`, 8.200 imágenes `224x224`, recorte ROI MediaPipe, originales + `_flip`):**
  * `A/`: 1.600 | `E/`: 1.800 | `I/`: 1.600 | `O/`: 1.600 | `U/`: 1.600.
  * **División fija sin fuga de datos (`metadata/splits.csv`, `seed=42`):** Train 5.740 (70%) | Val 1.230 (15%) | Test 1.230 (15%), estratificada por `etiqueta + usuario` y agrupando cada original con su `_flip`.
* **Estado actual (iteración v3 de `cnn_propia` preparada, pendiente de entrenar):**
  * Iteración **v2 completada** para los 3 modelos: **`cnn_propia`** `99.51%`, **`mobilenetv2`** `99.02%` y **`resnet50`** `99.84%` en Test (ver sección 5).
  * **Reorganización del proyecto** (rama `reorganizacion-config-hiperparametros`, pendiente de pull request a `main`): `src/` dividido por fases, `resultados/` con una carpeta por modelo y `config.py` dividido en `config/captura.py` y `config/entrenamiento.py`, con todos los hiperparámetros parametrizados (ver sección 2).
  * **Iteración v3 de `cnn_propia`** con nuevos hiperparámetros ya configurada, pendiente de entrenar (ver sección 4). La v2 se conserva como `modelos/cnn_propia_v2.keras` y `resultados/cnn_propia_v2/`.
  * **Limitación detectada en la evaluación:** los porcentajes de Test son optimistas porque la división es foto a foto (ver sección 6).

## 2. Arquitectura y estructura de archivos relevantes
* `main.py` — Sistema de captura automática con OpenCV/MediaPipe.
* `config/` — Configuración separada por fases:
  * `captura.py` — Cámara, MediaPipe, recorte ROI, rutas del dataset y `USUARIO` (cada miembro pone su nombre aquí).
  * `entrenamiento.py` — Todos los hiperparámetros, sin números fijos en el código: rutas de salida, división del dataset, bucle de entrenamiento y callbacks (`METRICA_MONITORIZADA`, *patience*, factor de reducción del learning rate), data augmentation (`AUG_*`), arquitectura de la CNN propia (`CNN_BLOQUES`, `CNN_REGULARIZACION_L2`, `CNN_DROPOUT_DENSA`...) y transfer learning (`TL_*`).
* `src/`:
  * `captura/` — Captura y dataset: `hand_detector.py`, `capture_manager.py`, `video_manager.py`, `invertir_dataset.py`.
  * `entrenamiento/` — Entrenamiento en Keras: `data_pipeline.py`, `modelos.py`, `entrenar.py`.
  * `evaluacion/` — Comparativa (`evaluar.py`) y demo en tiempo real optimizada: `demo_webcam.py` (ROI automático MediaPipe por defecto, inferencia compilada con `@tf.function`, hilo asíncrono sin bloqueos de cámara/teclado y carga bajo demanda con teclas `1`, `2`, `3`).
* `modelos/` — `cnn_propia_v2.keras` (14,0 MB, copia de la v2), `mobilenetv2.keras` (9,7 MB) y `resnet50.keras` (95,1 MB). `cnn_propia.keras` se generará al entrenar la v3.
* `resultados/` — Una carpeta por modelo con `metricas.json`, `historial.csv`, `curvas.png` y `matriz_confusion.csv/.png`:
  * `cnn_propia_v2/` (v2 conservada), `mobilenetv2/` y `resnet50/`. `cnn_propia/` se generará al entrenar la v3.
  * `comparativa/` — `comparativa_modelos.csv`, `curvas.png`, `metricas.png` y `matrices_confusion.png`.
* `metricas.json` guarda, además de los resultados, todos los hiperparámetros usados (augmentation, arquitectura y callbacks), para saber con qué configuración salió cada resultado.
* **Comandos:**
  ```powershell
  python main.py                                       # Capturar fotos
  python src/entrenamiento/entrenar.py --modelo todos  # Entrenar (o --modelo cnn_propia)
  python src/evaluacion/evaluar.py                     # Comparar modelos
  python src/evaluacion/demo_webcam.py                 # Demo en tiempo real
  ```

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

## 4. Iteración v3 de `cnn_propia` (configurada, pendiente de entrenar)

* **Motivación (análisis de `resultados/cnn_propia_v2/historial.csv`):**
  * La mejor época de la v2 fue la **30 de 30**: el modelo seguía aprendiendo cuando se cortó el entrenamiento.
  * La validación era **inestable**, con saltos bruscos entre épocas (época 27: `99.3%`, época 28: `89.5%`, época 29: `99.4%`), señal de un learning rate demasiado alto para una red entrenada desde cero.
* **Cambios en `config/entrenamiento.py`:**

| Hiperparámetro | v2 | v3 | Motivo |
| :--- | :---: | :---: | :--- |
| `EPOCAS` | 30 | **60** | Dar margen para terminar de aprender (EarlyStopping parará antes) |
| `LEARNING_RATE` | 1e-3 | **5e-4** | Estabilizar la validación |
| `PATIENCE_EARLY_STOPPING` | 6 | **10** | No cortar por un salto puntual de la validación |
| `PATIENCE_REDUCE_LR` | 3 | **4** | No bajar el learning rate por un solo mal salto |
| `AUG_ROTACION` | 0.08 (±29°) | **0.10** (±36°) | Más robustez a la inclinación de la muñeca |
| `AUG_ZOOM` | 0.10 | **0.15** | Más robustez a la distancia a la cámara |
| `AUG_TRASLACION` | 0.06 | **0.08** | Más robustez al centrado del recorte |
| `AUG_BRILLO` | 0.20 | **0.30** | Más robustez a la iluminación de la webcam |
| `AUG_CONTRASTE` | 0.20 | **0.30** | Más robustez a la iluminación y a cámaras distintas |

* Sin cambios: arquitectura, `BATCH_SIZE = 32`, `Dropout(0.4)`, `L2(1e-4)` y `TAMANO_IMAGEN = (224, 224)`.
* **Tiempo estimado:** unas 2,5–3 horas en CPU (unos 3 min por época, máximo 60 épocas).
* **Criterios para considerar que la v3 mejora a la v2:** validación sin saltos bruscos, mejor época antes de la última (que pare el EarlyStopping) y `val_loss` final menor que la de la v2 (`0.1134`).
* **Aviso para la comparativa:** el augmentation y los parámetros del bucle de entrenamiento son comunes a los 3 modelos. Si solo se reentrena `cnn_propia`, su v3 debe compararse con su v2, no con `mobilenetv2` y `resnet50` (entrenados con los valores de v2).

## 5. Resultados experimentales en Test (1.230 imágenes): v2 vs v1

### Resultados — Iteración v2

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

## 6. Limitación de la evaluación actual (importante para la memoria)
* La división Train/Val/Test se hace **foto a foto**, y `main.py` captura una foto cada `0.35 s`. En Test hay fotos casi idénticas a otras de Train (misma persona, misma sesión, misma luz, un fotograma de diferencia).
* Por eso los resultados en torno al **99% son optimistas** y no reflejan del todo el rendimiento con una persona o un entorno nuevos, como en la demo en directo.
* **Evaluación más honesta propuesta: dejar una persona fuera** (*leave-one-person-out*). Se entrena con 3 personas y se evalúa con la 4ª, rotando las 4 combinaciones. Criterio orientativo para considerar que `cnn_propia` está bien: media en torno al 90% o más, ninguna persona muy por debajo y una diferencia con `mobilenetv2` de unos 3–5 puntos como mucho.
* Complementar con una prueba en directo con `demo_webcam.py` (unas 20 repeticiones por vocal y persona, con luz y fondo distintos a los de la captura).

## 7. Próximos pasos
1. **Entrenar la v3 de `cnn_propia`** en la rama `reorganizacion-config-hiperparametros` (dejarlo por la noche):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   python src/entrenamiento/entrenar.py --modelo cnn_propia
   ```
2. Comparar las curvas de la v3 (`resultados/cnn_propia/curvas.png`) con las de la v2 (`resultados/cnn_propia_v2/curvas.png`) y subir el resultado a la rama.
3. Abrir el pull request hacia `main`, avisar al grupo (`config.py` pasa a `config/captura.py`: cada uno debe volver a poner su `USUARIO`) y hacer el merge cuando la v3 esté entrenada.
4. Implementar la evaluación **dejando una persona fuera** (sección 6).
5. Probar la demo en directo con webcam y redactar la memoria final integrando las tablas v1, v2 y v3 y las gráficas de `resultados/`.
