import os
import csv
import time
from datetime import datetime
import cv2

import config


class GestorCaptura:
    def __init__(self, id_sesion):
        self.id_sesion = id_sesion
        self.usuario = config.USUARIO.strip().lower()
        self.vocal_actual = None
        self.capturando = False
        self.ultimo_tiempo_captura = 0.0
        self.ultimos_puntos_guardados = None

        # Contador de imágenes capturadas en la tanda actual para cada vocal
        self.contador_tanda = {vocal: 0 for vocal in config.VOCALES_VALIDAS}

        self._preparar_directorios_y_csv()

    def _preparar_directorios_y_csv(self):
        for vocal in config.VOCALES_VALIDAS:
            os.makedirs(os.path.join(config.CARPETA_DATASET, vocal), exist_ok=True)

        os.makedirs(os.path.dirname(config.ARCHIVO_CSV), exist_ok=True)

        if not os.path.exists(config.ARCHIVO_CSV):
            with open(config.ARCHIVO_CSV, mode="w", newline="", encoding="utf-8") as f:
                escritor = csv.writer(f)
                escritor.writerow(["nombre_imagen", "etiqueta", "usuario", "fecha_hora", "sesion"])

    def _obtener_siguiente_numero_archivo(self, vocal):
        """
        Busca en dataset/<vocal> cuál es el último número para este usuario
        (ej. A_nacho_0012.jpg) para continuar sin sobrescribir fotos anteriores.
        """
        carpeta = os.path.join(config.CARPETA_DATASET, vocal)
        prefijo = f"{vocal}_{self.usuario}_"
        archivos = [a for a in os.listdir(carpeta) if a.startswith(prefijo) and a.endswith(".jpg")]
        if not archivos:
            return 1

        numeros = []
        for archivo in archivos:
            try:
                parte_num = archivo.replace(prefijo, "").split(".")[0]
                numeros.append(int(parte_num))
            except ValueError:
                continue

        return max(numeros) + 1 if numeros else 1

    def seleccionar_vocal(self, vocal):
        """Selecciona una vocal y activa la captura automática."""
        if vocal in config.VOCALES_VALIDAS:
            self.vocal_actual = vocal
            self.capturando = True
            self.ultimos_puntos_guardados = None
            print(f"[INFO] Captura iniciada para la vocal '{vocal}' (usuario: {self.usuario}).")

    def detener_captura(self):
        """Detiene la captura actual."""
        if self.capturando:
            print(f"[INFO] Captura detenida (vocal '{self.vocal_actual}').")
        self.capturando = False

    def reiniciar_contador_actual(self):
        """Reinicia a 0 el contador de la tanda actual sin borrar imágenes anteriores (para hacer el 2º intento)."""
        if self.vocal_actual:
            self.contador_tanda[self.vocal_actual] = 0
            self.ultimos_puntos_guardados = None
            print(f"[INFO] Contador de tanda a 0 para '{self.vocal_actual}' (las fotos anteriores se conservan).")

    def borrar_vocal_actual_usuario(self):
        """
        Borra todas las imágenes de la vocal actual pertenecientes a este usuario
        y elimina sus filas del CSV para poder empezar esa vocal desde 0 (0001).
        """
        if not self.vocal_actual:
            print("[AVISO] Selecciona primero una vocal (A, E, I, O, U) para borrar sus capturas.")
            return

        self.capturando = False
        vocal = self.vocal_actual
        carpeta = os.path.join(config.CARPETA_DATASET, vocal)
        prefijo = f"{vocal}_{self.usuario}_"

        borradas = 0
        for archivo in os.listdir(carpeta):
            if archivo.startswith(prefijo) and archivo.endswith(".jpg"):
                os.remove(os.path.join(carpeta, archivo))
                borradas += 1

        # Limpiar también las filas correspondientes en metadata/etiquetas.csv
        if os.path.exists(config.ARCHIVO_CSV):
            filas_conservar = []
            with open(config.ARCHIVO_CSV, mode="r", encoding="utf-8") as f:
                lector = csv.reader(f)
                cabecera = next(lector, ["nombre_imagen", "etiqueta", "usuario", "fecha_hora", "sesion"])
                for fila in lector:
                    if len(fila) >= 3 and not (fila[1] == vocal and fila[2] == self.usuario):
                        filas_conservar.append(fila)

            with open(config.ARCHIVO_CSV, mode="w", newline="", encoding="utf-8") as f:
                escritor = csv.writer(f)
                escritor.writerow(cabecera)
                escritor.writerows(filas_conservar)

        self.contador_tanda[vocal] = 0
        self.ultimos_puntos_guardados = None
        print(f"[BORRADO] Se eliminaron {borradas} imágenes de '{vocal}' del usuario '{self.usuario}'. Listo desde 0.")

    def intentar_guardar(self, imagen_a_guardar, mano_detectada, puntos_mano, detector):
        """
        Guarda la imagen (ROI o fotograma) si se cumplen las condiciones de captura inteligente.
        """
        if not self.capturando or self.vocal_actual is None:
            return False

        if not mano_detectada or puntos_mano is None or imagen_a_guardar is None:
            return False

        if self.contador_tanda[self.vocal_actual] >= config.MAX_IMAGENES_POR_VOCAL:
            print(f"[INFO] Tanda completada: {config.MAX_IMAGENES_POR_VOCAL} imágenes para '{self.vocal_actual}'.")
            self.capturando = False
            return False

        ahora = time.time()
        if (ahora - self.ultimo_tiempo_captura) < config.INTERVALO_MINIMO_SEGUNDOS:
            return False

        if not detector.es_postura_distinta(puntos_mano, self.ultimos_puntos_guardados):
            return False

        # Formato: A_nacho_0001.jpg
        num_archivo = self._obtener_siguiente_numero_archivo(self.vocal_actual)
        nombre_imagen = f"{self.vocal_actual}_{self.usuario}_{num_archivo:04d}.jpg"
        ruta_imagen = os.path.join(config.CARPETA_DATASET, self.vocal_actual, nombre_imagen)

        exito = cv2.imwrite(ruta_imagen, imagen_a_guardar)
        if not exito:
            return False

        fecha_hora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(config.ARCHIVO_CSV, mode="a", newline="", encoding="utf-8") as f:
            escritor = csv.writer(f)
            escritor.writerow([nombre_imagen, self.vocal_actual, self.usuario, fecha_hora, self.id_sesion])

        self.ultimo_tiempo_captura = ahora
        self.ultimos_puntos_guardados = puntos_mano
        self.contador_tanda[self.vocal_actual] += 1

        print(f"[CAPTURA] {nombre_imagen} ({self.contador_tanda[self.vocal_actual]}/{config.MAX_IMAGENES_POR_VOCAL})")
        return True
