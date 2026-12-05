"""Demo en tiempo real con webcam para los 3 modelos CNN de vocales LSE.

Características:
- Carga los 3 modelos entrenados desde `modelos/*.keras`.
- Cambio instantáneo en vivo con las teclas:
    `1` -> CNN Propia
    `2` -> MobileNetV2
    `3` -> ResNet50
    `M` -> Alternar entre ROI fijo en pantalla (por defecto) y ROI automático MediaPipe
    `Q` -> Salir
- Recorta el recuadro cuadrado (ROI), convierte BGR -> RGB, redimensiona a
  224x224 y aplica exactamente el mismo preprocesamiento de `src/data_pipeline.py`.
- Suavizado de predicciones mediante media móvil de los últimos 5 frames.
- Muestra en pantalla: modelo activo, vocal predicha, confianza, barras de
  probabilidad para A/E/I/O/U, latencia de inferencia (ms) y FPS.

Uso desde la raíz del proyecto (con `.venv` activado):
    python src/demo_webcam.py
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import keras
import numpy as np
import tensorflow as tf

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

import config  # noqa: E402
from src.data_pipeline import obtener_preprocesador  # noqa: E402

CLASES = list(config.VOCALES_VALIDAS)
VENTANA_SUAVIZADO = 5

INFO_MODELOS = {
    "1": {"clave": "cnn_propia", "nombre": "CNN Propia", "archivo": "cnn_propia.keras"},
    "2": {"clave": "mobilenetv2", "nombre": "MobileNetV2", "archivo": "mobilenetv2.keras"},
    "3": {"clave": "resnet50", "nombre": "ResNet50", "archivo": "resnet50.keras"},
}


def cargar_modelos(carpeta_modelos: Path) -> dict[str, dict]:
    """Carga los modelos disponibles en `modelos/*.keras` y ejecuta un warmup inicial."""
    cargados: dict[str, dict] = {}
    dummy = np.zeros((1, config.TAMANO_IMAGEN[0], config.TAMANO_IMAGEN[1], 3), dtype=np.float32)

    for tecla, meta in INFO_MODELOS.items():
        ruta = carpeta_modelos / meta["archivo"]
        if not ruta.exists():
            print(f"[AVISO] No se encontró {ruta}. La tecla [{tecla}] quedará deshabilitada.")
            continue

        print(f"Cargando [{tecla}] {meta['nombre']} desde {ruta.name}...")
        modelo = keras.models.load_model(ruta, compile=False)
        preprocesar = obtener_preprocesador(meta["clave"])

        # Warmup para evitar picos de latencia en el primer frame al cambiar de modelo
        _ = modelo(preprocesar(tf.convert_to_tensor(dummy)), training=False)

        cargados[tecla] = {
            **meta,
            "modelo": modelo,
            "preprocesar": preprocesar,
        }

    if not cargados:
        raise FileNotFoundError(
            f"No se encontró ningún modelo `.keras` en {carpeta_modelos}. "
            "Entrena primero con `python src/entrenar.py --modelo cnn_propia`."
        )
    return cargados


def calcular_roi_fijo(ancho: int, alto: int) -> tuple[int, int, int, int]:
    """Calcula un recuadro cuadrado centrado en la zona derecha de la pantalla."""
    lado = int(min(ancho, alto) * 0.62)
    lado = max(224, min(lado, alto - 80))
    # Colocar el ROI a la derecha para dejar libre el panel HUD izquierdo
    x2 = ancho - 35
    x1 = max(0, x2 - lado)
    y1 = max(55, (alto - lado) // 2)
    y2 = min(alto - 40, y1 + lado)
    # Asegurar cuadrado exacto
    lado_real = min(x2 - x1, y2 - y1)
    x1 = x2 - lado_real
    y2 = y1 + lado_real
    return (x1, y1, x2, y2)


def predecir_roi(
    recorte_bgr: np.ndarray, entrada_modelo: dict
) -> tuple[np.ndarray, float, np.ndarray]:
    """Convierte BGR->RGB, redimensiona a 224x224, preprocesa e infiere con el modelo activo."""
    recorte_resized_bgr = cv2.resize(
        recorte_bgr, config.TAMANO_IMAGEN, interpolation=cv2.INTER_LINEAR
    )
    recorte_rgb = cv2.cvtColor(recorte_resized_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    lote = np.expand_dims(recorte_rgb, axis=0)

    t0 = time.perf_counter()
    lote_prep = entrada_modelo["preprocesar"](tf.convert_to_tensor(lote))
    probs = entrada_modelo["modelo"](lote_prep, training=False).numpy()[0]
    latencia_ms = (time.perf_counter() - t0) * 1000.0
    return probs, latencia_ms, recorte_resized_bgr


def dibujar_hud(
    frame: np.ndarray,
    tecla_activa: str,
    modelos_cargados: dict[str, dict],
    probs_suavizadas: np.ndarray | None,
    latencia_ms: float,
    fps: float,
    caja_roi: tuple[int, int, int, int] | None,
    miniatura_roi: np.ndarray | None,
    modo_mediapipe: bool,
) -> None:
    """Dibuja el panel informativo, barras de probabilidad, ROI y métricas en vivo."""
    alto, ancho = frame.shape[:2]
    panel_ancho = min(275, ancho // 2)

    # Panel lateral semitransparente
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_ancho, alto), (22, 24, 28), -1)
    cv2.rectangle(overlay, (panel_ancho, alto - 34), (ancho, alto), (22, 24, 28), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    # Título y selector de modelos
    cv2.putText(
        frame, "DEMO LSE - VOCALES", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2
    )
    y_cursor = 54
    for tecla in ("1", "2", "3"):
        meta = INFO_MODELOS[tecla]
        disponible = tecla in modelos_cargados
        activo = tecla == tecla_activa
        if activo:
            color = (80, 235, 120)
            prefijo = ">"
        elif disponible:
            color = (185, 190, 195)
            prefijo = " "
        else:
            color = (95, 95, 95)
            prefijo = "x"
        cv2.putText(
            frame,
            f"{prefijo}[{tecla}] {meta['nombre']}",
            (12, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2 if activo else 1,
        )
        y_cursor += 22

    # Predicción principal
    cv2.line(frame, (12, y_cursor + 2), (panel_ancho - 12, y_cursor + 2), (70, 75, 85), 1)
    y_cursor += 28

    if probs_suavizadas is not None:
        idx_max = int(np.argmax(probs_suavizadas))
        vocal_pred = CLASES[idx_max]
        confianza = float(probs_suavizadas[idx_max]) * 100.0
        color_pred = (80, 235, 120) if confianza >= 75.0 else (0, 210, 255)

        cv2.putText(
            frame, "Prediccion:", (14, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1
        )
        cv2.putText(
            frame,
            vocal_pred,
            (118, y_cursor + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.65,
            color_pred,
            3,
        )
        cv2.putText(
            frame,
            f"{confianza:5.1f}%",
            (178, y_cursor + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            color_pred,
            2,
        )
    else:
        cv2.putText(
            frame, "Sin mano en ROI", (14, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 200, 255), 2
        )

    # Barras de probabilidad para A, E, I, O, U
    y_barras = y_cursor + 34
    ancho_barra_max = panel_ancho - 108
    idx_ganador = int(np.argmax(probs_suavizadas)) if probs_suavizadas is not None else -1

    for idx, vocal in enumerate(CLASES):
        prob = float(probs_suavizadas[idx]) if probs_suavizadas is not None else 0.0
        y_fila = y_barras + idx * 30
        es_ganador = idx == idx_ganador
        color_barra = (80, 235, 120) if es_ganador else (210, 150, 60)

        cv2.putText(
            frame,
            vocal,
            (14, y_fila + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255) if es_ganador else (190, 190, 190),
            2 if es_ganador else 1,
        )
        x_ini = 40
        cv2.rectangle(frame, (x_ini, y_fila), (x_ini + ancho_barra_max, y_fila + 16), (55, 58, 65), -1)
        ancho_relleno = int(ancho_barra_max * np.clip(prob, 0.0, 1.0))
        if ancho_relleno > 0:
            cv2.rectangle(
                frame, (x_ini, y_fila), (x_ini + ancho_relleno, y_fila + 16), color_barra, -1
            )
        cv2.putText(
            frame,
            f"{prob * 100:4.1f}%",
            (x_ini + ancho_barra_max + 8, y_fila + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (230, 230, 230),
            1,
        )

    # Rendimiento en vivo (ms y FPS)
    y_perf = y_barras + len(CLASES) * 30 + 18
    cv2.line(frame, (12, y_perf - 10), (panel_ancho - 12, y_perf - 10), (70, 75, 85), 1)
    cv2.putText(
        frame,
        f"Inferencia: {latencia_ms:5.1f} ms",
        (14, y_perf + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 230, 110),
        2,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:4.1f} | Suavizado: {VENTANA_SUAVIZADO}f",
        (14, y_perf + 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 220, 255),
        1,
    )
    modo_txt = "ROI: MediaPipe Auto" if modo_mediapipe else "ROI: Recuadro Fijo"
    cv2.putText(
        frame,
        modo_txt,
        (14, y_perf + 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (170, 180, 190),
        1,
    )

    # Recuadro ROI en el frame principal
    if caja_roi is not None:
        x1, y1, x2, y2 = caja_roi
        cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 235, 120), 2)
        etiqueta_roi = "Coloca la mano aqui (ROI 224x224)" if not modo_mediapipe else "ROI Mano (MediaPipe)"
        cv2.putText(
            frame,
            etiqueta_roi,
            (x1, max(22, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (80, 235, 120),
            2,
        )

    # Miniatura del recorte 224x224 que entra a la red (esquina inferior izquierda del panel)
    if miniatura_roi is not None and alto >= 440:
        tam_mini = 86
        mini = cv2.resize(miniatura_roi, (tam_mini, tam_mini))
        x_m = panel_ancho - tam_mini - 12
        y_m = alto - tam_mini - 10
        if y_m > y_perf + 62:
            frame[y_m : y_m + tam_mini, x_m : x_m + tam_mini] = mini
            cv2.rectangle(frame, (x_m, y_m), (x_m + tam_mini, y_m + tam_mini), (180, 180, 180), 1)

    # Barra inferior de controles
    cv2.putText(
        frame,
        "[1] CNN Propia  [2] MobileNetV2  [3] ResNet50  [M] ROI Fijo/Auto  [Q] Salir",
        (panel_ancho + 12, alto - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (220, 220, 220),
        1,
    )


def ejecutar_demo(indice_camara: int, modelo_inicial: str, usar_mediapipe: bool) -> None:
    modelos_cargados = cargar_modelos(RAIZ_PROYECTO / config.CARPETA_MODELOS)
    tecla_activa = (
        modelo_inicial if modelo_inicial in modelos_cargados else next(iter(modelos_cargados))
    )

    detector_manos = None
    modo_mediapipe = usar_mediapipe
    if modo_mediapipe:
        from src.hand_detector import DetectorManos

        detector_manos = DetectorManos()

    camara = cv2.VideoCapture(indice_camara)
    camara.set(cv2.CAP_PROP_FRAME_WIDTH, max(config.ANCHO_CAMARA, 800))
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, max(config.ALTO_CAMARA, 480))

    if not camara.isOpened():
        raise RuntimeError(
            f"No se pudo abrir la cámara con índice {indice_camara}. "
            "Prueba con `--camara 1` si tienes varias cámaras."
        )

    historial_probs: deque[np.ndarray] = deque(maxlen=VENTANA_SUAVIZADO)
    historial_ms: deque[float] = deque(maxlen=VENTANA_SUAVIZADO)
    tiempo_anterior = time.perf_counter()
    fps_suavizado = 0.0

    print("\nDemo en directo iniciada. Pulsa 1/2/3 para cambiar de modelo, M para ROI, Q para salir.")

    try:
        while True:
            ok, frame = camara.read()
            if not ok:
                print("[AVISO] No se pudo leer el fotograma de la webcam.")
                break

            # Vista espejo natural para colocar la mano fácilmente
            frame = cv2.flip(frame, 1)
            frame_limpio = frame.copy()
            alto, ancho = frame.shape[:2]

            if modo_mediapipe and detector_manos is not None:
                mano_detectada, _, _, caja_roi = detector_manos.detectar(frame_limpio)
                if not mano_detectada:
                    caja_roi = None
            else:
                caja_roi = calcular_roi_fijo(ancho, alto)

            probs_suavizadas = None
            miniatura_roi = None
            latencia_ms = float(np.mean(historial_ms)) if historial_ms else 0.0

            if caja_roi is not None:
                x1, y1, x2, y2 = caja_roi
                recorte_bgr = frame_limpio[y1:y2, x1:x2]
                if recorte_bgr.size > 0:
                    probs, ms_frame, miniatura_roi = predecir_roi(
                        recorte_bgr, modelos_cargados[tecla_activa]
                    )
                    historial_probs.append(probs)
                    historial_ms.append(ms_frame)
                    probs_suavizadas = np.mean(historial_probs, axis=0)
                    latencia_ms = float(np.mean(historial_ms))
            else:
                historial_probs.clear()

            ahora = time.perf_counter()
            dt = max(ahora - tiempo_anterior, 1e-6)
            tiempo_anterior = ahora
            fps_actual = 1.0 / dt
            fps_suavizado = fps_actual if fps_suavizado == 0.0 else (0.8 * fps_suavizado + 0.2 * fps_actual)

            dibujar_hud(
                frame=frame,
                tecla_activa=tecla_activa,
                modelos_cargados=modelos_cargados,
                probs_suavizadas=probs_suavizadas,
                latencia_ms=latencia_ms,
                fps=fps_suavizado,
                caja_roi=caja_roi,
                miniatura_roi=miniatura_roi,
                modo_mediapipe=modo_mediapipe,
            )

            cv2.imshow("Demo LSE - Reconocimiento de Vocales (Keras)", frame)
            tecla = cv2.waitKey(1) & 0xFF

            if tecla in (ord("q"), ord("Q"), 27):
                break
            if chr(tecla) in modelos_cargados and chr(tecla) != tecla_activa:
                tecla_activa = chr(tecla)
                historial_probs.clear()
                historial_ms.clear()
                print(f"Modelo activo -> [{tecla_activa}] {modelos_cargados[tecla_activa]['nombre']}")
            elif tecla in (ord("m"), ord("M")):
                modo_mediapipe = not modo_mediapipe
                if modo_mediapipe and detector_manos is None:
                    from src.hand_detector import DetectorManos

                    detector_manos = DetectorManos()
                historial_probs.clear()
                print(f"Modo ROI -> {'MediaPipe automático' if modo_mediapipe else 'Recuadro fijo'}")
    finally:
        camara.release()
        cv2.destroyAllWindows()
        if detector_manos is not None:
            detector_manos.cerrar()


def parsear_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Demo en tiempo real con webcam para los 3 modelos Keras de vocales LSE."
    )
    parser.add_argument(
        "--camara",
        type=int,
        default=config.INDICE_CAMARA,
        help=f"Índice de la cámara (por defecto: {config.INDICE_CAMARA}).",
    )
    parser.add_argument(
        "--modelo-inicial",
        type=str,
        default="2",
        choices=["1", "2", "3"],
        help="Modelo inicial: 1=CNN Propia, 2=MobileNetV2 (defecto), 3=ResNet50.",
    )
    parser.add_argument(
        "--mediapipe",
        action="store_true",
        help="Inicia directamente con detección automática de mano mediante MediaPipe.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parsear_argumentos()
    ejecutar_demo(
        indice_camara=args.camara,
        modelo_inicial=args.modelo_inicial,
        usar_mediapipe=args.mediapipe,
    )
