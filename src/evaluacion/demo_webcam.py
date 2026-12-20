"""Demo en tiempo real con webcam para los 3 modelos CNN de vocales LSE.

Características:
- ROI automático de MediaPipe por defecto (idéntico al usado al capturar el dataset).
- Carga bajo demanda (lazy loading): al iniciar solo carga el modelo inicial y
  carga los otros al pulsar `1`, `2` o `3` por primera vez.
- Inferencia compilada con `@tf.function` y ejecutada en un hilo en segundo plano
  para mantener la webcam, MediaPipe y los controles de teclado siempre fluidos.
- Controles en la ventana de la cámara:
    `1` -> CNN Propia
    `2` -> MobileNetV2
    `3` -> ResNet50
    `M` -> Alternar entre ROI automático MediaPipe (por defecto) y ROI fijo
    `G` -> Empezar o parar el registro para diagnóstico (src/diagnostico/)
    `A`, `E`, `I`, `O`, `U` -> Marcar la vocal real durante el registro
    `L` -> Cambiar la condición de luz marcada en el registro
    `Q` / `Esc` -> Salir

Por defecto carga la última versión de cada modelo (`modelos/<modelo>_v<N>.keras`)
y muestra la versión en pantalla (por ejemplo, `CNN Propia (iter. 3)`).

Uso desde la raíz del proyecto (con `.venv` activado):
    python src/evaluacion/demo_webcam.py
    python src/evaluacion/demo_webcam.py --version cnn_propia=2   # probar una versión anterior
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

# Asegurar que la raíz del proyecto sea el directorio de trabajo (evita problemas de rutas con 'º' en Windows)
RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
os.chdir(RAIZ_PROYECTO)
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

import cv2  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from config import captura as cfg_captura  # noqa: E402
from config import entrenamiento as cfg  # noqa: E402
from src import versiones  # noqa: E402
from src.preparacion.gris_clahe import gris_clahe  # noqa: E402
from src.preparacion.mascara_mano import puntos_en_recorte, quitar_fondo  # noqa: E402
from src.diagnostico.registro_webcam import RegistroWebcam  # noqa: E402
from src.entrenamiento.data_pipeline import obtener_preprocesador  # noqa: E402

CLASES = list(cfg.VOCALES_VALIDAS)
VENTANA_SUAVIZADO = 5
# Con 0.8, en el Test y las sesiones de nacho la v5 sigue mostrando el 95% de los aciertos y
# oculta más de la mitad de los fallos (resultados/evaluacion/sesiones/umbral.csv).
UMBRAL_CONFIANZA = 0.8
NOMBRE_VENTANA = "Demo LSE - Reconocimiento de Vocales (Keras)"

INFO_MODELOS = {
    "1": {"clave": "cnn_propia", "nombre": "CNN Propia"},
    "2": {"clave": "mobilenetv2", "nombre": "MobileNetV2"},
    "3": {"clave": "resnet50", "nombre": "ResNet50"},
}
MODELOS_VALIDOS = tuple(meta["clave"] for meta in INFO_MODELOS.values())


def detectar_modelos_disponibles(elegidas: dict[str, list[int]]) -> dict[str, Path]:
    """Busca la versión a usar de cada modelo (sin cargarlo aún en RAM).

    Usa la versión indicada con `--version` o, si no, la última completa. Añade la
    versión al nombre que se muestra en pantalla (`CNN Propia (iter. 3)`).
    """
    disponibles: dict[str, Path] = {}
    for tecla, meta in INFO_MODELOS.items():
        lista = versiones.resolver_versiones(meta["clave"], elegidas)
        if not lista:
            print(f"[AVISO] No hay ninguna versión de {meta['clave']}. La tecla [{tecla}] quedará deshabilitada.")
            continue
        if len(lista) > 1:
            raise SystemExit(f"La demo solo puede cargar una versión de {meta['clave']} a la vez.")
        version = lista[0]
        meta["nombre"] = f"{meta['nombre']} (iter. {version})"
        meta["version"] = version
        disponibles[tecla] = versiones.ruta_modelo(meta["clave"], version)
    if not disponibles:
        raise FileNotFoundError(
            f"No se encontró ningún modelo entrenado en {versiones.CARPETA_MODELOS}. "
            "Entrena primero con `python src/entrenamiento/entrenar.py --modelo cnn_propia`."
        )
    return disponibles


def cargar_modelo_unico(tecla: str, ruta: Path) -> dict:
    """Carga un modelo `.keras`, compila su inferencia con `@tf.function` y hace warmup."""
    meta = INFO_MODELOS[tecla]
    print(f"Cargando [{tecla}] {meta['nombre']} desde {ruta.name}...")
    t0 = time.perf_counter()

    modelo = keras.models.load_model(ruta, compile=False)
    datos = versiones.configuracion_datos(meta["clave"], meta["version"])
    preprocesar = obtener_preprocesador(meta["clave"])

    lado = int(modelo.input_shape[1])

    @tf.function(input_signature=[tf.TensorSpec(shape=[1, lado, lado, 3], dtype=tf.float32)])
    def inferir_rapido(lote_rgb: tf.Tensor) -> tf.Tensor:
        return modelo(preprocesar(lote_rgb), training=False)

    # Warmup para compilar el grafo antes del primer frame real
    dummy = tf.zeros((1, lado, lado, 3), dtype=tf.float32)
    _ = inferir_rapido(dummy).numpy()

    dt_carga = time.perf_counter() - t0
    print(f"  -> [{tecla}] {meta['nombre']} listo en {dt_carga:.2f} s ({lado}x{lado}).")

    return {
        **meta,
        "modelo": modelo,
        "inferir": inferir_rapido,
        "lado": lado,
        "imagen": datos["imagen"],
    }


def calcular_roi_fijo(ancho: int, alto: int) -> tuple[int, int, int, int]:
    """Calcula un recuadro cuadrado centrado en la zona derecha de la pantalla."""
    lado = int(min(ancho, alto) * 0.62)
    lado = max(224, min(lado, alto - 80))
    x2 = ancho - 35
    x1 = max(0, x2 - lado)
    y1 = max(55, (alto - lado) // 2)
    y2 = min(alto - 40, y1 + lado)
    lado_real = min(x2 - x1, y2 - y1)
    x1 = x2 - lado_real
    y2 = y1 + lado_real
    return (x1, y1, x2, y2)


class MotorInferenciaAsincrono:
    """
    Ejecuta la inferencia de Keras en un hilo separado para que la webcam,
    MediaPipe y la lectura del teclado vayan siempre fluidos sin bloqueos.
    """

    def __init__(self, modelos_disponibles: dict[str, Path], tecla_inicial: str) -> None:
        self.modelos_disponibles = modelos_disponibles
        self.modelos_cargados: dict[str, dict] = {}
        self.tecla_activa = tecla_inicial
        self.cargando_tecla: str | None = None

        self._lock = threading.Lock()
        self._evento_trabajo = threading.Event()
        self._detener = False

        self._roi_pendiente: np.ndarray | None = None
        self._tecla_solicitada: str | None = None
        self._version_modelo = 0

        self.historial_probs: deque[np.ndarray] = deque(maxlen=VENTANA_SUAVIZADO)
        self.historial_ms: deque[float] = deque(maxlen=VENTANA_SUAVIZADO)

        # Cargar el modelo inicial de forma síncrona antes de abrir la ventana
        self.modelos_cargados[tecla_inicial] = cargar_modelo_unico(
            tecla_inicial, modelos_disponibles[tecla_inicial]
        )

        self._hilo = threading.Thread(target=self._bucle_worker, daemon=True)
        self._hilo.start()

    def solicitar_cambio_modelo(self, nueva_tecla: str) -> None:
        """Cambia el modelo activo (cargándolo en segundo plano si aún no está en RAM)."""
        if nueva_tecla not in self.modelos_disponibles:
            return
        with self._lock:
            if nueva_tecla == self.tecla_activa and self.cargando_tecla is None:
                return
            self._tecla_solicitada = nueva_tecla
            self._version_modelo += 1
            self.historial_probs.clear()
            self.historial_ms.clear()
            if nueva_tecla in self.modelos_cargados:
                self.tecla_activa = nueva_tecla
                self.cargando_tecla = None
                self._tecla_solicitada = None
                print(f"Modelo activo -> [{nueva_tecla}] {INFO_MODELOS[nueva_tecla]['nombre']}")
            else:
                self.cargando_tecla = nueva_tecla
                print(f"Cargando bajo demanda -> [{nueva_tecla}] {INFO_MODELOS[nueva_tecla]['nombre']}...")
        self._evento_trabajo.set()

    def enviar_roi(self, recorte_bgr: np.ndarray | None) -> None:
        """Envía el recorte más reciente al worker (descarta frames viejos automáticamente)."""
        with self._lock:
            if recorte_bgr is None:
                self._roi_pendiente = None
                self.historial_probs.clear()
            else:
                self._roi_pendiente = recorte_bgr
                self._evento_trabajo.set()

    def imagen_activa(self) -> str | None:
        """`imagen` con la que se entrenó el modelo activo (`original`, `sin_fondo` o `gris_clahe`)."""
        with self._lock:
            entrada = self.modelos_cargados.get(self.tecla_activa)
            return entrada["imagen"] if entrada else None

    def limpiar_historial(self) -> None:
        with self._lock:
            self.historial_probs.clear()
            self.historial_ms.clear()

    def obtener_estado(self) -> tuple[str, str | None, np.ndarray | None, float, set[str]]:
        with self._lock:
            probs = np.mean(self.historial_probs, axis=0) if self.historial_probs else None
            latencia = float(np.mean(self.historial_ms)) if self.historial_ms else 0.0
            return (
                self.tecla_activa,
                self.cargando_tecla,
                probs,
                latencia,
                set(self.modelos_cargados.keys()),
            )

    def _bucle_worker(self) -> None:
        while not self._detener:
            self._evento_trabajo.wait(timeout=0.05)
            self._evento_trabajo.clear()

            if self._detener:
                break

            # 1. Atender primero si hay una carga bajo demanda pendiente
            with self._lock:
                tecla_cargar = self._tecla_solicitada
                self._tecla_solicitada = None

            if tecla_cargar is not None and tecla_cargar not in self.modelos_cargados:
                try:
                    entrada = cargar_modelo_unico(
                        tecla_cargar, self.modelos_disponibles[tecla_cargar]
                    )
                    with self._lock:
                        self.modelos_cargados[tecla_cargar] = entrada
                        self.tecla_activa = tecla_cargar
                        self.cargando_tecla = None
                        self._version_modelo += 1
                        self.historial_probs.clear()
                        self.historial_ms.clear()
                    print(f"Modelo activo -> [{tecla_cargar}] {entrada['nombre']}")
                except Exception as exc:
                    print(f"[ERROR] No se pudo cargar el modelo [{tecla_cargar}]: {exc}")
                    with self._lock:
                        self.cargando_tecla = None
                continue

            # 2. Tomar el recorte ROI más reciente
            with self._lock:
                if self.cargando_tecla is not None:
                    continue
                recorte_bgr = self._roi_pendiente
                self._roi_pendiente = None
                tecla_actual = self.tecla_activa
                version_actual = self._version_modelo
                entrada_modelo = self.modelos_cargados.get(tecla_actual)

            if recorte_bgr is None or entrada_modelo is None:
                continue

            lado = entrada_modelo["lado"]
            if recorte_bgr.shape[0] != lado:
                recorte_bgr = cv2.resize(recorte_bgr, (lado, lado), interpolation=cv2.INTER_LINEAR)
            recorte_rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
            lote = np.expand_dims(recorte_rgb, axis=0)

            t0 = time.perf_counter()
            probs = entrada_modelo["inferir"](tf.convert_to_tensor(lote)).numpy()[0]
            latencia_ms = (time.perf_counter() - t0) * 1000.0

            with self._lock:
                if version_actual == self._version_modelo:
                    self.historial_probs.append(probs)
                    self.historial_ms.append(latencia_ms)

    def cerrar(self) -> None:
        self._detener = True
        self._evento_trabajo.set()
        self._hilo.join(timeout=1.5)


VERDE = (80, 235, 120)
NARANJA = (0, 210, 255)
GRIS_LINEA = (70, 75, 85)


def _texto(frame: np.ndarray, texto: str, pos: tuple[int, int], escala: float, color, grosor: int = 1) -> None:
    cv2.putText(frame, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor)


def _dibujar_selector(frame, y, tecla_activa, cargando_tecla, modelos_disponibles, modelos_en_ram) -> int:
    """Lista de modelos con su estado (activo, cargando, en RAM, sin cargar o no disponible)."""
    for tecla, meta in INFO_MODELOS.items():
        activo = tecla == tecla_activa and cargando_tecla is None
        cargando = tecla == cargando_tecla
        en_ram = tecla in modelos_en_ram
        if cargando:
            color, prefijo, sufijo = NARANJA, "*", " (cargando...)"
        elif activo:
            color, prefijo, sufijo = VERDE, ">", ""
        elif tecla in modelos_disponibles:
            color = (195, 200, 205) if en_ram else (145, 150, 155)
            prefijo, sufijo = " ", "" if en_ram else " (click tecla)"
        else:
            color, prefijo, sufijo = (85, 85, 85), "x", ""
        _texto(frame, f"{prefijo}[{tecla}] {meta['nombre']}{sufijo}", (12, y), 0.48, color, 2 if (activo or cargando) else 1)
        y += 22
    return y


def _dibujar_prediccion(frame, y, cargando_tecla, probs) -> None:
    """Vocal predicha y su confianza; "?" en naranja por debajo de `UMBRAL_CONFIANZA`."""
    if cargando_tecla is not None:
        _texto(frame, f"Cargando {INFO_MODELOS[cargando_tecla]['nombre']}...", (14, y), 0.52, NARANJA, 2)
    elif probs is not None:
        idx = int(np.argmax(probs))
        seguro = probs[idx] >= UMBRAL_CONFIANZA
        color = VERDE if seguro else NARANJA
        _texto(frame, "Prediccion:", (14, y), 0.52, (200, 200, 200))
        _texto(frame, CLASES[idx] if seguro else "?", (118, y + 12), 1.65, color, 3)
        _texto(frame, f"{probs[idx] * 100:5.1f}%", (178, y + 6), 0.68, color, 2)
    else:
        _texto(frame, "Sin mano detectada", (14, y), 0.55, (0, 200, 255), 2)


def _dibujar_barras(frame, y, panel_ancho, probs) -> None:
    """Una barra de probabilidad por vocal; la ganadora en verde."""
    ancho_max = panel_ancho - 108
    ganador = int(np.argmax(probs)) if probs is not None else -1
    for idx, vocal in enumerate(CLASES):
        prob = float(probs[idx]) if probs is not None else 0.0
        y_fila = y + idx * 30
        es_ganador = idx == ganador
        _texto(frame, vocal, (14, y_fila + 14), 0.58, (255, 255, 255) if es_ganador else (190, 190, 190),
               2 if es_ganador else 1)
        cv2.rectangle(frame, (40, y_fila), (40 + ancho_max, y_fila + 16), (55, 58, 65), -1)
        relleno = int(ancho_max * np.clip(prob, 0.0, 1.0))
        if relleno > 0:
            cv2.rectangle(frame, (40, y_fila), (40 + relleno, y_fila + 16), VERDE if es_ganador else (210, 150, 60), -1)
        _texto(frame, f"{prob * 100:4.1f}%", (48 + ancho_max, y_fila + 13), 0.46, (230, 230, 230))


def dibujar_hud(
    frame: np.ndarray,
    tecla_activa: str,
    cargando_tecla: str | None,
    modelos_disponibles: dict[str, Path],
    modelos_en_ram: set[str],
    probs_suavizadas: np.ndarray | None,
    latencia_ms: float,
    fps: float,
    caja_roi: tuple[int, int, int, int] | None,
    miniatura_roi: np.ndarray | None,
    modo_mediapipe: bool,
) -> None:
    """Dibuja el panel informativo, barras de probabilidad, ROI y métricas en vivo."""
    alto, ancho = frame.shape[:2]
    panel_ancho = min(330, ancho // 2)  # cabe "[1] CNN Propia (iter. N) (cargando...)"

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_ancho, alto), (22, 24, 28), -1)
    cv2.rectangle(overlay, (panel_ancho, alto - 34), (ancho, alto), (22, 24, 28), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    _texto(frame, "DEMO LSE - VOCALES", (14, 28), 0.62, (255, 255, 255), 2)
    y = _dibujar_selector(frame, 54, tecla_activa, cargando_tecla, modelos_disponibles, modelos_en_ram)
    cv2.line(frame, (12, y + 2), (panel_ancho - 12, y + 2), GRIS_LINEA, 1)
    y += 28
    _dibujar_prediccion(frame, y, cargando_tecla, probs_suavizadas)
    _dibujar_barras(frame, y + 34, panel_ancho, probs_suavizadas)

    y_perf = y + 34 + len(CLASES) * 30 + 18
    cv2.line(frame, (12, y_perf - 10), (panel_ancho - 12, y_perf - 10), GRIS_LINEA, 1)
    _texto(frame, f"Inferencia: {latencia_ms:5.1f} ms", (14, y_perf + 10), 0.55, (255, 230, 110), 2)
    _texto(frame, f"FPS camara: {fps:4.1f} | Suavizado: {VENTANA_SUAVIZADO}f", (14, y_perf + 34), 0.46, (200, 220, 255))
    modo = "ROI: MediaPipe Auto (igual dataset)" if modo_mediapipe else "ROI: Recuadro Fijo"
    _texto(frame, modo, (14, y_perf + 56), 0.43, (170, 180, 190))

    if caja_roi is not None:
        x1, y1, x2, y2 = caja_roi
        cv2.rectangle(frame, (x1, y1), (x2, y2), VERDE, 2)
        etiqueta = "ROI Mano (MediaPipe)" if modo_mediapipe else "Coloca la mano aqui (ROI Fijo)"
        _texto(frame, etiqueta, (x1, max(22, y1 - 10)), 0.52, VERDE, 2)

    # Miniatura del recorte que entra a la red, en la esquina inferior del panel
    if miniatura_roi is not None and alto >= 440:
        lado = 86
        x_m, y_m = panel_ancho - lado - 12, alto - lado - 10
        if y_m > y_perf + 62:
            frame[y_m : y_m + lado, x_m : x_m + lado] = cv2.resize(miniatura_roi, (lado, lado))
            cv2.rectangle(frame, (x_m, y_m), (x_m + lado, y_m + lado), (180, 180, 180), 1)

    _texto(frame, "[1] CNN Propia  [2] MobileNetV2  [3] ResNet50  [M] ROI Auto/Fijo  [Q] Salir",
           (panel_ancho + 12, alto - 12), 0.43, (220, 220, 220))


def ejecutar_demo(
    indice_camara: int,
    modelo_inicial: str,
    usar_mediapipe: bool,
    elegidas: dict[str, list[int]] | None = None,
) -> None:
    modelos_disponibles = detectar_modelos_disponibles(elegidas or {})
    tecla_inicial = (
        modelo_inicial if modelo_inicial in modelos_disponibles else next(iter(modelos_disponibles))
    )

    motor = MotorInferenciaAsincrono(modelos_disponibles, tecla_inicial)

    detector_manos = None
    modo_mediapipe = usar_mediapipe
    if modo_mediapipe:
        from src.captura.hand_detector import DetectorManos

        detector_manos = DetectorManos()

    camara = cv2.VideoCapture(indice_camara)
    # Misma resolución que al capturar: el margen del recorte va en píxeles y con otra
    # resolución la mano saldría a otra escala que en el dataset.
    camara.set(cv2.CAP_PROP_FRAME_WIDTH, cfg_captura.ANCHO_CAMARA)
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg_captura.ALTO_CAMARA)

    if not camara.isOpened():
        motor.cerrar()
        if detector_manos is not None:
            detector_manos.cerrar()
        raise RuntimeError(
            f"No se pudo abrir la cámara con índice {indice_camara}. "
            "Prueba con `--camara 1` si tienes varias cámaras."
        )

    tiempo_anterior = time.perf_counter()
    fps_suavizado = 0.0
    registro = RegistroWebcam()

    print(
        "\nDemo en directo iniciada (ROI MediaPipe por defecto, carga bajo demanda).\n"
        "Haz clic en la ventana de la cámara y pulsa:\n"
        "  [1] CNN Propia | [2] MobileNetV2 | [3] ResNet50 | [M] Cambiar ROI | [Q] Salir\n"
        "  [G] Registro para diagnóstico | [A E I O U] Vocal real | [L] Condición de luz"
    )

    try:
        while True:
            ok, frame = camara.read()
            if not ok:
                print("[AVISO] No se pudo leer el fotograma de la webcam.")
                break

            frame = cv2.flip(frame, 1)
            frame_limpio = frame.copy()
            alto, ancho = frame.shape[:2]

            puntos_mano = None
            if modo_mediapipe and detector_manos is not None:
                mano_detectada, puntos_mano, mano_landmarks, caja_roi = detector_manos.detectar(frame_limpio)
                if not mano_detectada:
                    caja_roi = None
                else:
                    # Dibujar suavemente el esqueleto sobre el frame de visualización
                    detector_manos.dibujar_mano(frame, mano_landmarks, None)
            else:
                caja_roi = calcular_roi_fijo(ancho, alto)

            miniatura_roi = None
            if caja_roi is not None:
                x1, y1, x2, y2 = caja_roi
                recorte_bgr = frame_limpio[y1:y2, x1:x2]
                if recorte_bgr.size > 0:
                    miniatura_roi = cv2.resize(
                        recorte_bgr, cfg.TAMANO_IMAGEN, interpolation=cv2.INTER_LINEAR
                    )
                    # Sin puntos (ROI fijo) no hay máscara: el modelo recibe el recorte con fondo.
                    imagen = motor.imagen_activa()
                    if puntos_mano is not None and imagen == "sin_fondo":
                        puntos_roi = puntos_en_recorte(
                            puntos_mano, frame_limpio.shape, caja_roi, miniatura_roi.shape[0]
                        )
                        miniatura_roi = quitar_fondo(miniatura_roi, puntos_roi)
                    if imagen == "gris_clahe":
                        miniatura_roi = gris_clahe(miniatura_roi)
                    motor.enviar_roi(miniatura_roi)
                else:
                    motor.enviar_roi(None)
            else:
                motor.enviar_roi(None)

            (
                tecla_activa,
                cargando_tecla,
                probs_suavizadas,
                latencia_ms,
                modelos_en_ram,
            ) = motor.obtener_estado()

            if probs_suavizadas is not None and cargando_tecla is None:
                info_activa = INFO_MODELOS[tecla_activa]
                registro.registrar(probs_suavizadas, info_activa["clave"], info_activa["version"])

            ahora = time.perf_counter()
            dt = max(ahora - tiempo_anterior, 1e-6)
            tiempo_anterior = ahora
            fps_actual = 1.0 / dt
            fps_suavizado = fps_actual if fps_suavizado == 0.0 else (0.85 * fps_suavizado + 0.15 * fps_actual)

            dibujar_hud(
                frame=frame,
                tecla_activa=tecla_activa,
                cargando_tecla=cargando_tecla,
                modelos_disponibles=modelos_disponibles,
                modelos_en_ram=modelos_en_ram,
                probs_suavizadas=probs_suavizadas,
                latencia_ms=latencia_ms,
                fps=fps_suavizado,
                caja_roi=caja_roi,
                miniatura_roi=miniatura_roi,
                modo_mediapipe=modo_mediapipe,
            )

            cv2.imshow(NOMBRE_VENTANA, frame)
            tecla = cv2.waitKey(1) & 0xFF

            # Permitir cerrar también con la X de la ventana
            if cv2.getWindowProperty(NOMBRE_VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break

            if tecla == 255:
                continue

            if tecla in (ord("q"), ord("Q"), 27):
                break
            elif tecla in (ord("1"), ord("2"), ord("3")):
                motor.solicitar_cambio_modelo(chr(tecla))
            elif tecla in (ord("m"), ord("M")):
                modo_mediapipe = not modo_mediapipe
                if modo_mediapipe and detector_manos is None:
                    from src.captura.hand_detector import DetectorManos

                    detector_manos = DetectorManos()
                motor.limpiar_historial()
                print(f"Modo ROI -> {'MediaPipe automático' if modo_mediapipe else 'Recuadro fijo'}")
            elif tecla in (ord("g"), ord("G")):
                print(registro.alternar())
            elif tecla in (ord("l"), ord("L")):
                print(registro.ciclar_luz())
            elif chr(tecla).upper() in CLASES:
                print(registro.marcar_vocal(chr(tecla).upper()))
    finally:
        registro.cerrar()
        motor.cerrar()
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
        default=cfg_captura.INDICE_CAMARA,
        help=f"Índice de la cámara (por defecto: {cfg_captura.INDICE_CAMARA}).",
    )
    parser.add_argument(
        "--modelo-inicial",
        type=str,
        default="1",
        choices=["1", "2", "3"],
        help="Modelo inicial: 1=CNN Propia (defecto), 2=MobileNetV2, 3=ResNet50.",
    )
    parser.add_argument(
        "--roi-fijo",
        action="store_true",
        help="Inicia con recuadro fijo en lugar del ROI automático de MediaPipe.",
    )
    versiones.anadir_argumento_version(parser)
    return parser.parse_args()


if __name__ == "__main__":
    args = parsear_argumentos()
    ejecutar_demo(
        indice_camara=args.camara,
        modelo_inicial=args.modelo_inicial,
        usar_mediapipe=not args.roi_fijo,
        elegidas=versiones.parsear_versiones(args.version, MODELOS_VALIDOS),
    )
