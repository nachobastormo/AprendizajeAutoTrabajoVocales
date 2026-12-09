# AprendizajeAutoTrabajoVocales - Captura de Dataset LSE (A, E, I, O, U)

Sistema automático en Python (**OpenCV + MediaPipe Hands**) para capturar y etiquetar nuestro propio dataset de imágenes de las cinco vocales de la Lengua de Signos Española (**A, E, I, O, U**), recortadas automáticamente a la región de la mano (**ROI de `224x224` píxeles**) listas para entrenar la red neuronal convolucional (CNN).

---

## 1. Requisitos previos

1. Tener instalado **Visual Studio Code (VS Code)**.
2. Tener instalado **Python 3.10** (recomendado para compatibilidad directa con MediaPipe Hands).
   - Para comprobar si lo tienes instalado, abre una terminal y escribe:
     ```powershell
     py --list
     ```
   - Si no tienes Python 3.10, puedes descargarlo desde la web oficial de Python (64-bit) marcando *"Add Python to PATH"*.

---

## 2. Pasos para instalar el proyecto en tu portátil (solo la primera vez)

Abre una terminal en VS Code dentro de la carpeta del proyecto y ejecuta estos **3 comandos**:

```powershell
# 1. Crear el entorno virtual (.venv) con Python 3.10
py -3.10 -m venv .venv

# 2. Activar el entorno virtual (en Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. Instalar las librerías necesarias (OpenCV, MediaPipe, NumPy)
pip install -r requirements.txt
```

> **Nota si PowerShell da error de permisos al activar `.venv`**: ejecuta antes `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` y vuelve a activar `.venv`.

---

## 3. IMPORTANTE: Poner tu nombre antes de capturar

Para que no se pisen los nombres de las imágenes cuando los 4 subamos nuestras fotos a GitHub, **cada uno debe poner su nombre en `config/captura.py`** antes de empezar:

1. Abre el archivo **`config/captura.py`**.
2. En la línea 4, cambia el valor de `USUARIO` por tu nombre (en minúsculas, sin espacios ni tildes):
   ```python
   USUARIO = "nacho"   # <-- Cámbialo por tu nombre: "pablo", "lucia", etc.
   ```
3. Así tus imágenes se guardarán como `A_tunombre_0001.jpg`, `A_tunombre_0002.jpg`, etc., y nunca chocarán con las del resto del grupo.

---

## 4. Cómo ejecutar el programa y cómo funciona

Ejecuta **`main.py`** dándole al botón **Run** arriba a la derecha en VS Code o escribiendo en la terminal:

```powershell
python main.py
```

### Qué hace el programa automáticamente
1. Abre la webcam y detecta los **21 puntos de tu mano** con MediaPipe.
2. Dibuja un **recuadro verde cuadrado (ROI)** siguiendo tu mano.
3. En la esquina superior derecha muestra una **miniatura** de lo que realmente se va a guardar: un recorte limpio de `224x224` píxeles (sin puntos ni líneas pintadas encima), centrado solo en tu mano para que la CNN aprenda el gesto y no el fondo de tu habitación.
4. Cuando pulsas una vocal, empieza a sacar fotos automáticamente cada `0.35` segundos **solo si detecta la mano y si hay un pequeño cambio de posición/postura** (evitando guardar fotos idénticas si te quedas congelado).
5. Se detiene solo al llegar a **100 imágenes** de esa tanda.

### Controles del teclado (con la ventana de la cámara activa)

| Tecla | Función |
| :---: | :--- |
| **`A`, `E`, `I`, `O`, `U`** | Selecciona esa vocal y **empieza a capturar** automáticamente (hasta 100 fotos). |
| **`S`** | **Pausa / detiene** la captura en cualquier momento. |
| **`R`** | **Reinicia el contador a `0/100`** para hacer tu **2º intento** de esa vocal (conserva las 100 fotos anteriores y sigue numerando desde la `0101` hasta la `0200`). |
| **`B`** | **Borra desde 0** todas las fotos de **tu usuario** de la vocal actual y las limpia del CSV (por si te has equivocado de gesto y quieres repetir esa vocal desde `0001`). |
| **`Q`** | Guarda todo, cierra el vídeo de la sesión y **sale del programa**. |

---

## 5. Cómo vamos a capturar el Dataset (Objetivo del grupo)

Cada uno de los **4 integrantes** hará **2 tandas de 100 fotos por cada vocal** (`200` fotos por vocal por persona = **800 fotos por vocal en total**).

Para conseguir una buena **variabilidad lumínica** y que la CNN funcione en cualquier entorno:
- **1ª tanda (100 fotos, del `0001` al `0100`)**: Con **buena iluminación** (luz encendida o luz natural clara).
- **2ª tanda (100 fotos, del `0101` al `0200`)**: Con **poca luz / distinta iluminación** (luz apagada, persiana bajada o cambiando la orientación respecto a la luz, siempre que MediaPipe siga detectando la mano).

### Pasos recomendados:
1. Ejecuta `main.py` con **buena luz**.
2. Pon la mano haciendo el signo de la **vocal A** (consulta la imagen del enunciado: puño cerrado con el pulgar pegado al lateral).
3. Pulsa **`A`** y, mientras llega de `0` a `100`, mueve suavemente la mano (acércala un poco, aléjala un poco, inclina levemente la muñeca) procurando que tu cara no quede justo detrás de la mano.
4. Haz lo mismo para la 1ª tanda de **`E`**, **`I`**, **`O`** y **`U`** (100 fotos de cada una con buena luz).
5. Cambia la iluminación (**poca luz / distinta luz**), pulsa **`R`** en cada vocal (o vuelve a abrir el programa) y captura la **2ª tanda** de **`A`**, **`E`**, **`I`**, **`O`** y **`U`** (se guardarán automáticamente de la `0101` a la `0200` sin borrar las primeras).
6. Pulsa **`Q`** para salir.

---

## 6. Estructura del proyecto

```text
AprendizajeAutoTrabajoVocales/
├── main.py                 # Programa principal (ejecutar este archivo)
├── config/
│   ├── captura.py          # Configuración de la captura (cambiar aquí USUARIO = "tu_nombre")
│   └── entrenamiento.py    # Hiperparámetros de entrenamiento, augmentation y arquitecturas
├── requirements.txt        # Dependencias del proyecto
├── README.md               # Esta guía
├── src/
│   ├── captura/                # 1. Crear el dataset
│   │   ├── hand_detector.py    # Detección con MediaPipe y cálculo del recorte cuadrado (ROI)
│   │   ├── capture_manager.py  # Guardado automático de fotos y registro en CSV
│   │   ├── video_manager.py    # Grabación del vídeo original de la sesión
│   │   └── invertir_dataset.py # Genera las copias en espejo (_flip) del dataset
│   ├── entrenamiento/          # 2. Entrenar los modelos
│   │   ├── data_pipeline.py    # División Train/Val/Test y preprocesado
│   │   ├── modelos.py          # Arquitecturas: cnn_propia, mobilenetv2, resnet50
│   │   └── entrenar.py         # python src/entrenamiento/entrenar.py --modelo todos
│   ├── evaluacion/             # 3. Probar y comparar
│   │   ├── evaluar.py          # python src/evaluacion/evaluar.py
│   │   └── demo_webcam.py      # python src/evaluacion/demo_webcam.py
│   └── versiones.py            # Numeración automática de versiones (v1, v2, v3...)
├── modelos/                # Modelos entrenados: <modelo>_v<N>.keras (p. ej. cnn_propia_v3.keras)
├── resultados/
│   ├── cnn_propia_v3/      # Una carpeta por versión: metricas.json, historial.csv, curvas.png, matriz_confusion.csv/.png
│   ├── ...
│   └── comparativa/        # comparativa_modelos.csv, curvas.png, metricas.png, matrices_confusion.png
├── dataset/                # Imágenes recortadas (224x224) organizadas por clase
│   ├── A/
│   ├── E/
│   ├── I/
│   ├── O/
│   └── U/
├── metadata/
│   └── etiquetas.csv       # Registro con nombre_imagen, etiqueta, usuario, fecha_hora, sesion
└── videos/                 # Vídeos completos de cada sesión (se guardan solo en local)
```

---

## 7. Subir tus capturas a GitHub

Cuando termines tus 200 capturas de cada vocal, ejecuta en la terminal:

```powershell
git pull
git add dataset/ metadata/
git commit -m "Añadidas capturas de vocales de TU_NOMBRE"
git push
```
*(Antes de hacer `git push`, acuérdate de hacer `git pull` primero para traer las fotos que hayan subido los demás).*
