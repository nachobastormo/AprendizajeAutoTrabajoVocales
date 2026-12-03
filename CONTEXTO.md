# Contexto del Proyecto: P3 - Reconocimiento de Vocales en Lengua de Signos Española (LSE)

## 1. Objetivo del proyecto y estado actual general
* **Objetivo:** Diseñar, implementar, entrenar y evaluar redes neuronales convolucionales (CNN) en **Keras** capaces de clasificar las 5 vocales (**A, E, I, O, U**) en Lengua de Signos Española a partir de imágenes de manos.
* **Requisito clave:** Implementar y comparar al menos **3 modelos distintos**, justificando todas las decisiones técnicas para la memoria final (la evaluación y justificación tienen un peso alto en la rúbrica).
* **Estado actual:** Fase de recolección de datos finalizada. Ya contamos con el dataset actualizado y limpio de **8.200 imágenes con variabilidad** (`224x224`, recorte ROI de la mano, incluyendo originales + copias invertidas `_flip` tratadas como imágenes independientes para simular ambas manos):
  * `A/`: 1.600 imágenes (800 originales + 800 `_flip`)
  * `E/`: 1.800 imágenes (900 originales + 900 `_flip`)
  * `I/`: 1.600 imágenes (800 originales + 800 `_flip`)
  * `O/`: 1.600 imágenes (800 originales + 800 `_flip`)
  * `U/`: 1.600 imágenes (800 originales + 800 `_flip`)
* Estamos en el punto exacto de comenzar el preprocesamiento y la implementación de los 3 modelos.

## 2. Arquitectura y estructura de archivos relevantes
* El código de entrenamiento está pendiente de generarse en este entorno.
* **Estructura base actual del proyecto:**
  * `main.py`, `config.py` — Sistema de captura automática con OpenCV y MediaPipe Hands (recorte ROI `224x224`).
  * `src/` — Módulos de captura (`hand_detector.py`, `capture_manager.py`, `video_manager.py`) e inversión horizontal del dataset (`invertir_dataset.py`).
  * `dataset/` — Contiene las 8.200 imágenes organizadas en 5 subcarpetas etiquetadas por clase (`A/`, `E/`, `I/`, `O/`, `U/`), numeradas consecutivamente sin saltos por usuario (`jaume`, `jose`, `luis`, `nacho`).
  * `metadata/etiquetas.csv` — Registro limpio y sincronizado con las 8.200 imágenes.
  * `CONTEXTO.md` — Este archivo de contexto para mantener la sincronización entre equipos.
  * *(Pendiente de crear)* Scripts o notebooks modulares para: preprocesamiento/carga de datos, entrenamiento de los 3 modelos y script de evaluación comparativa (métricas y matrices de confusión).

## 3. Decisiones técnicas importantes (y el porqué)
* **Framework:** Keras, por su facilidad para combinar modelos creados desde cero (`Sequential` / API Funcional) con arquitecturas preentrenadas (`tf.keras.applications`).
* **Dataset de 8.200 imágenes con variabilidad:** Se amplió el conjunto de datos con variaciones (iluminación buena/baja, ángulos, fondos/posiciones, 4 personas distintas e inversión horizontal `_flip` tratada como muestras independientes de la otra mano) para reducir el *overfitting* y mejorar la capacidad de generalización de las redes.
* **Selección de los 3 modelos a comparar:**
  1. **CNN Propia desde cero (`Sequential`, estilo mini-VGG):** Sirve como modelo base (*baseline*). Permite controlar exactamente cada capa (`Conv2D`, `MaxPooling2D`, `Dropout`, `Dense`), cumplir con el requisito de diseño propio y justificar la arquitectura teóricamente.
  2. **Transfer Learning con `MobileNetV2` (pesos `imagenet`):** Arquitectura ligera basada en *Depthwise Separable Convolutions*. Se elige por su eficiencia computacional y para evaluar su viabilidad en aplicaciones reales (tiempo real / dispositivos móviles).
  3. **Transfer Learning con `ResNet50` (pesos `imagenet`):** Arquitectura profunda con conexiones residuales (*skip connections*). Se elige para contrastar frente a `MobileNetV2` si una red más profunda y pesada logra mayor precisión en gestos visualmente similares, o si penaliza demasiado en tiempo de entrenamiento y riesgo de sobreajuste.

## 4. Funcionalidades completadas hasta el momento
* Captura, limpieza, renumeración consecutiva, inversión horizontal (`_flip`), organización y etiquetado del dataset propio (8.200 imágenes repartidas en las 5 clases: A, E, I, O, U, con `metadata/etiquetas.csv` 100% consistente).
* Definición de la estrategia experimental y selección justificada de las 3 arquitecturas en Keras.

## 5. Problemas conocidos o pendientes y próximos pasos inmediatos
* **Riesgos / puntos críticos a vigilar:**
  * **Similitud entre clases:** Las vocales **A, E y O** tienen formas de puño cerrado muy parecidas en LSE; habrá que revisar específicamente la matriz de confusión para detectar errores entre ellas.
  * **Preprocesamiento específico:** Cada modelo de `keras.applications` requiere su propia función de normalización (`preprocess_input`) y tamaño de entrada compatible (p. ej., `224x224`).
* **Próximos pasos inmediatos (en orden):**
  1. Crear el pipeline de carga y división del dataset (**Train / Validation / Test**) asegurando estratificación entre las 5 clases.
  2. Implementar y entrenar el **Modelo 1 (CNN propia desde cero)** con *callbacks* (`EarlyStopping`, `ModelCheckpoint`) y guardar historial de métricas.
  3. Implementar y entrenar el **Modelo 2 (`MobileNetV2`)** congelando la base preentrenada y entrenando la cabecera de clasificación de 5 neuronas (`softmax`).
  4. Implementar y entrenar el **Modelo 3 (`ResNet50`)** bajo las mismas condiciones de división de datos para que la comparativa sea justa.
  5. Generar gráficas comparativas (Accuracy, Loss, tiempo de entrenamiento, número de parámetros) y matrices de confusión de los 3 modelos para la memoria.
