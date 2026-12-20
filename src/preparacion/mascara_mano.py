"""Quita el fondo de un recorte de la mano a partir de los 21 puntos de MediaPipe.

La máscara es el esqueleto de la mano engordado: palma rellena y cada hueso como una
línea gruesa. La usan tanto `mediapipe_dataset.py` (fotos guardadas) como la demo
(webcam en directo), para que el modelo vea lo mismo al entrenar y al predecir.
"""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

from src.captura import hand_detector  # noqa: F401  (aplica el parche de rutas de MediaPipe)

CONEXIONES = list(mp.solutions.hands.HAND_CONNECTIONS)
PUNTOS_PALMA = [0, 1, 2, 5, 9, 13, 17]

# Fracción del tamaño de la mano. Se prefiere que sobre algo de fondo a cortar dedos.
GROSOR_DEDO = 0.32
SUAVIZADO_BORDE = 0.08


def _tamano_mano(puntos: np.ndarray) -> float:
    largo_palma = np.linalg.norm(puntos[0] - puntos[9])
    ancho_palma = np.linalg.norm(puntos[5] - puntos[17])
    # Con la mano apuntando a la cámara (O, U) la palma se ve corta; el ancho compensa.
    return max(largo_palma, 1.2 * ancho_palma, 1.0)


def mascara_mano(alto: int, ancho: int, puntos_px: np.ndarray) -> np.ndarray:
    """Máscara float32 en [0, 1] de tamaño (alto, ancho)."""
    puntos = np.asarray(puntos_px, dtype=np.float32)[:, :2]
    tamano = _tamano_mano(puntos)
    grosor = max(3, int(round(GROSOR_DEDO * tamano)))

    mascara = np.zeros((alto, ancho), dtype=np.uint8)
    enteros = np.round(puntos).astype(np.int32)
    cv2.fillPoly(mascara, [cv2.convexHull(enteros[PUNTOS_PALMA])], 255)
    for a, b in CONEXIONES:
        cv2.line(mascara, tuple(enteros[a]), tuple(enteros[b]), 255, grosor, cv2.LINE_AA)
    for p in enteros:
        cv2.circle(mascara, tuple(p), grosor // 2, 255, -1, cv2.LINE_AA)

    sigma = max(1.0, SUAVIZADO_BORDE * tamano)
    return cv2.GaussianBlur(mascara, (0, 0), sigma).astype(np.float32) / 255.0


def quitar_fondo(imagen: np.ndarray, puntos_px: np.ndarray) -> np.ndarray:
    """Pone a negro todo lo que no es mano. `puntos_px` en píxeles de `imagen`."""
    mascara = mascara_mano(imagen.shape[0], imagen.shape[1], puntos_px)
    return (imagen.astype(np.float32) * mascara[..., None]).astype(imagen.dtype)


def reflejar_puntos(puntos: np.ndarray, ancho: int) -> np.ndarray:
    """Puntos de la misma mano en la imagen invertida horizontalmente (la copia `_flip`)."""
    reflejados = puntos.copy()
    reflejados[:, 0] = ancho - 1 - reflejados[:, 0]
    return reflejados


def puntos_en_recorte(puntos_norm, shape_frame, caja_roi, lado: int) -> np.ndarray:
    """Pasa los puntos normalizados del fotograma completo a píxeles de un recorte `lado`x`lado`."""
    alto_frame, ancho_frame = shape_frame[:2]
    x1, y1, x2, y2 = caja_roi
    return np.array(
        [
            ((x * ancho_frame - x1) * lado / (x2 - x1), (y * alto_frame - y1) * lado / (y2 - y1))
            for x, y, *_ in puntos_norm
        ],
        dtype=np.float32,
    )


class DetectorRecortes:
    """Busca la mano en un recorte ya hecho (foto del dataset).

    La mano ocupa casi todo el recorte y al detector de palmas le cuesta; un borde negro
    alrededor y una confianza más baja recuperan casi todos los fallos.
    """

    INTENTOS = ((0.3, 56, 1.0), (0.3, 0, 1.0), (0.3, 112, 1.0), (0.1, 56, 1.0), (0.1, 112, 1.0), (0.1, 112, 0.7))

    def __init__(self) -> None:
        self._detectores = {
            confianza: mp.solutions.hands.Hands(
                static_image_mode=True, max_num_hands=1, min_detection_confidence=confianza
            )
            for confianza in {c for c, _, _ in self.INTENTOS}
        }

    def detectar(self, imagen_bgr: np.ndarray, con_z: bool = False) -> np.ndarray | None:
        """Puntos (21, 2) en píxeles de `imagen_bgr`, o None si no se encuentra la mano.

        Con `con_z`, (21, 3): la profundidad de MediaPipe en la misma escala que x.
        """
        alto, ancho = imagen_bgr.shape[:2]
        for confianza, borde, escala in self.INTENTOS:
            imagen = imagen_bgr if escala == 1.0 else cv2.resize(
                imagen_bgr, (int(ancho * escala), int(alto * escala))
            )
            h, w = imagen.shape[:2]
            imagen = cv2.copyMakeBorder(imagen, borde, borde, borde, borde, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            resultado = self._detectores[confianza].process(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
            if not resultado.multi_hand_landmarks:
                continue
            H, W = imagen.shape[:2]
            puntos = np.array(
                [
                    ((lm.x * W - borde) * ancho / w, (lm.y * H - borde) * alto / h, lm.z * W * ancho / w)
                    for lm in resultado.multi_hand_landmarks[0].landmark
                ],
                dtype=np.float32,
            )
            return puntos if con_z else puntos[:, :2]
        return None

    def cerrar(self) -> None:
        for detector in self._detectores.values():
            detector.close()
