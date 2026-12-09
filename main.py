import os
from datetime import datetime
import cv2

# Asegurar que el directorio de trabajo sea siempre la carpeta del proyecto
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from config import captura as cfg
from src.captura.hand_detector import DetectorManos
from src.captura.capture_manager import GestorCaptura
from src.captura.video_manager import GestorVideo


def dibujar_interfaz(fotograma_vista, mano_detectada, gestor_captura, imagen_roi=None):
    """Muestra en pantalla el estado del sistema, la vocal actual, el contador y una miniatura del ROI."""
    vocal_texto = gestor_captura.vocal_actual if gestor_captura.vocal_actual else "Ninguna"
    capturadas = (
        gestor_captura.contador_tanda[gestor_captura.vocal_actual]
        if gestor_captura.vocal_actual
        else 0
    )

    # Fondo semitransparente superior para que el texto se lea bien
    overlay = fotograma_vista.copy()
    cv2.rectangle(overlay, (0, 0), (fotograma_vista.shape[1], 115), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, fotograma_vista, 0.45, 0, fotograma_vista)

    # 1. Estado de captura (indicador visual)
    if gestor_captura.capturando:
        estado_txt = "CAPTURANDO"
        color_estado = (0, 255, 0)  # Verde
        cv2.circle(fotograma_vista, (25, 25), 10, (0, 0, 255), -1)
    else:
        estado_txt = "PAUSADO (Pulsa A, E, I, O, U)"
        color_estado = (0, 215, 255)  # Amarillo

    cv2.putText(fotograma_vista, f"Estado: {estado_txt}", (45, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color_estado, 2)

    # 2. Estado de detección de mano y usuario activo
    txt_mano = "SI" if mano_detectada else "NO"
    color_mano = (0, 255, 0) if mano_detectada else (0, 0, 255)
    cv2.putText(fotograma_vista, f"Mano: {txt_mano}  |  Usuario: {gestor_captura.usuario}", (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_mano, 2)

    # 3. Vocal seleccionada y contador
    cv2.putText(
        fotograma_vista,
        f"Vocal: {vocal_texto}  |  Capturas: {capturadas}/{cfg.MAX_IMAGENES_POR_VOCAL}",
        (15, 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # 4. Mostrar miniatura del ROI (lo que realmente se guarda para la CNN) en la esquina superior derecha
    if imagen_roi is not None:
        mini_tam = 110
        miniatura = cv2.resize(imagen_roi, (mini_tam, mini_tam))
        x_offset = fotograma_vista.shape[1] - mini_tam - 5
        y_offset = 5
        fotograma_vista[y_offset:y_offset + mini_tam, x_offset:x_offset + mini_tam] = miniatura
        cv2.rectangle(
            fotograma_vista,
            (x_offset, y_offset),
            (x_offset + mini_tam, y_offset + mini_tam),
            (0, 255, 0),
            2
        )

    # Controles en la parte inferior
    alto = fotograma_vista.shape[0]
    cv2.putText(
        fotograma_vista,
        "[A,E,I,O,U] Vocal | [S] Parar | [R] 2o intento | [B] Borrar vocal de 0 | [Q] Salir",
        (10, alto - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (230, 230, 230),
        1
    )


def main():
    id_sesion = f"{cfg.USUARIO.strip().lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    print(f"=== Iniciando sistema de captura LSE (Sesión: {id_sesion}) ===")

    camara = cv2.VideoCapture(cfg.INDICE_CAMARA)
    camara.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.ANCHO_CAMARA)
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.ALTO_CAMARA)

    if not camara.isOpened():
        print("[ERROR] No se pudo abrir la webcam.")
        return

    ancho_real = int(camara.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto_real = int(camara.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detector = DetectorManos()
    gestor_captura = GestorCaptura(id_sesion)
    gestor_video = GestorVideo(id_sesion, ancho_real, alto_real)

    print("Controles: [A,E,I,O,U] Capturar | [S] Detener | [R] Nuevo intento (conserva fotos) | [B] Borrar vocal de 0 | [Q] Salir")

    try:
        while True:
            exito, fotograma = camara.read()
            if not exito:
                print("[ERROR] No se pudo leer el fotograma de la cámara.")
                break

            fotograma = cv2.flip(fotograma, 1)

            # Fotograma limpio para grabar el vídeo completo y extraer el ROI sin líneas dibujadas
            fotograma_limpio = fotograma.copy()
            gestor_video.grabar_fotograma(fotograma_limpio)

            # Detectar mano y calcular su recuadro (ROI)
            mano_detectada, puntos_mano, mano_landmarks, caja_roi = detector.detectar(fotograma_limpio)

            # Extraer el recorte cuadrado (224x224) de la mano
            imagen_roi = detector.extraer_roi(fotograma_limpio, caja_roi) if cfg.USAR_ROI else fotograma_limpio

            # Intentar guardar la imagen (el ROI limpio de la mano)
            gestor_captura.intentar_guardar(imagen_roi, mano_detectada, puntos_mano, detector)

            # Dibujar esqueleto, recuadro verde del ROI y textos en la ventana principal
            detector.dibujar_mano(fotograma, mano_landmarks, caja_roi)
            dibujar_interfaz(fotograma, mano_detectada, gestor_captura, imagen_roi)

            cv2.imshow("Captura de Vocales LSE", fotograma)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla != 255:
                caracter = chr(tecla).upper()
                if caracter in cfg.VOCALES_VALIDAS:
                    gestor_captura.seleccionar_vocal(caracter)
                elif caracter == "S":
                    gestor_captura.detener_captura()
                elif caracter == "R":
                    gestor_captura.reiniciar_contador_actual()
                elif caracter == "B":
                    gestor_captura.borrar_vocal_actual_usuario()
                elif caracter == "Q":
                    print("[INFO] Saliendo del programa...")
                    break
    finally:
        camara.release()
        gestor_video.cerrar()
        detector.cerrar()
        cv2.destroyAllWindows()
        print("=== Sesión finalizada correctamente ===")


if __name__ == "__main__":
    main()
