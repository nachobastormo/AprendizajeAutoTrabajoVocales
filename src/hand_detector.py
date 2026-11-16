import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.python import solution_base

import config

# Ajuste para que MediaPipe funcione en Windows aunque la ruta tenga caracteres como 'º' o tildes
_ruta_relativa_sb = os.path.relpath(solution_base.__file__)
_abspath_original = os.path.abspath
os.path.abspath = lambda p: _ruta_relativa_sb if p == solution_base.__file__ else _abspath_original(p)


class DetectorManos:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_dibujo = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=config.MAX_MANOS,
            min_detection_confidence=config.CONFIANZA_DETECCION,
            min_tracking_confidence=config.CONFIANZA_SEGUIMIENTO
        )

    def detectar(self, fotograma):
        """
        Procesa el fotograma (BGR) y devuelve:
        - mano_detectada (bool)
        - lista_puntos: lista de 21 coordenadas (x, y, z) o None
        - mano_landmarks: objeto de MediaPipe para dibujar el esqueleto
        - caja_roi: tupla (x1, y1, x2, y2) del recuadro cuadrado alrededor de la mano o None
        """
        fotograma_rgb = cv2.cvtColor(fotograma, cv2.COLOR_BGR2RGB)
        resultado = self.hands.process(fotograma_rgb)

        if resultado.multi_hand_landmarks:
            mano = resultado.multi_hand_landmarks[0]
            puntos = [(lm.x, lm.y, lm.z) for lm in mano.landmark]
            caja_roi = self.calcular_caja_roi(fotograma.shape, puntos)
            return True, puntos, mano, caja_roi

        return False, None, None, None

    def calcular_caja_roi(self, shape_imagen, puntos):
        """
        Calcula un recuadro CUADRADO centrado en la mano a partir de los 21 puntos,
        añadiendo un margen para que los dedos nunca salgan cortados.
        """
        alto, ancho = shape_imagen[:2]
        xs = [int(p[0] * ancho) for p in puntos]
        ys = [int(p[1] * alto) for p in puntos]

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        # Hacer que el recorte sea cuadrado usando el lado mayor + margen
        lado = max(x_max - x_min, y_max - y_min) + 2 * config.MARGEN_ROI_PIXELES
        centro_x = (x_min + x_max) // 2
        centro_y = (y_min + y_max) // 2

        x1 = max(0, centro_x - lado // 2)
        y1 = max(0, centro_y - lado // 2)
        x2 = min(ancho, x1 + lado)
        y2 = min(alto, y1 + lado)

        # Ajustar origen si el recuadro tocó el borde derecho o inferior
        x1 = max(0, x2 - lado)
        y1 = max(0, y2 - lado)

        return (x1, y1, x2, y2)

    def extraer_roi(self, fotograma_limpio, caja_roi):
        """Recorta la región de la mano y la redimensiona a TAMANO_ROI x TAMANO_ROI (ej. 224x224)."""
        if caja_roi is None:
            return None
        x1, y1, x2, y2 = caja_roi
        recorte = fotograma_limpio[y1:y2, x1:x2]
        if recorte.size == 0:
            return None
        return cv2.resize(recorte, (config.TAMANO_ROI, config.TAMANO_ROI))

    def dibujar_mano(self, fotograma, mano_landmarks, caja_roi=None):
        """Dibuja los 21 puntos, sus conexiones y el recuadro verde del ROI."""
        if mano_landmarks is not None:
            self.mp_dibujo.draw_landmarks(
                fotograma,
                mano_landmarks,
                self.mp_hands.HAND_CONNECTIONS
            )
        if caja_roi is not None:
            x1, y1, x2, y2 = caja_roi
            cv2.rectangle(fotograma, (x1, y1), (x2, y2), (0, 255, 0), 2)

    def es_postura_distinta(self, puntos_actuales, puntos_anteriores):
        """
        Compara los 21 puntos actuales con los de la última foto guardada
        para evitar guardar imágenes prácticamente idénticas.
        """
        if puntos_anteriores is None:
            return True

        arr_actual = np.array(puntos_actuales)
        arr_anterior = np.array(puntos_anteriores)

        distancia_media = np.mean(np.linalg.norm(arr_actual - arr_anterior, axis=1))
        return distancia_media >= config.UMBRAL_MOVIMIENTO_MANO

    def cerrar(self):
        self.hands.close()
