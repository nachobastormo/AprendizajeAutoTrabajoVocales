import os
import cv2
from config import captura as cfg


class GestorVideo:
    def __init__(self, id_sesion, ancho, alto):
        os.makedirs(cfg.CARPETA_VIDEOS, exist_ok=True)
        self.nombre_video = f"sesion_{id_sesion}.mp4"
        self.ruta_video = os.path.join(cfg.CARPETA_VIDEOS, self.nombre_video)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.escritor = cv2.VideoWriter(
            self.ruta_video,
            fourcc,
            cfg.FPS_VIDEO,
            (ancho, alto)
        )

    def grabar_fotograma(self, fotograma_original):
        """Guarda cada fotograma original en el vídeo de la sesión."""
        if self.escritor.isOpened():
            self.escritor.write(fotograma_original)

    def cerrar(self):
        if self.escritor.isOpened():
            self.escritor.release()
            print(f"[VIDEO] Vídeo original guardado en: {self.ruta_video}")
