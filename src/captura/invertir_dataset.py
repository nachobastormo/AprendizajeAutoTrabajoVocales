import os
import sys
import csv
from datetime import datetime
import cv2

# Asegurar que la raíz del proyecto esté en sys.path y como directorio de trabajo
RAIZ_PROYECTO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if RAIZ_PROYECTO not in sys.path:
    sys.path.insert(0, RAIZ_PROYECTO)
os.chdir(RAIZ_PROYECTO)

from config import captura as cfg

SUFIJO_FLIP = "_flip"


def cargar_csv_existente():
    """Carga las filas actuales de metadata/etiquetas.csv para evitar duplicados."""
    filas_por_nombre = {}
    if not os.path.exists(cfg.ARCHIVO_CSV):
        return filas_por_nombre

    with open(cfg.ARCHIVO_CSV, mode="r", encoding="utf-8") as f:
        lector = csv.reader(f)
        next(lector, None)  # Saltar cabecera
        for fila in lector:
            if len(fila) >= 5:
                filas_por_nombre[fila[0]] = fila

    return filas_por_nombre


def inferir_usuario(nombre_archivo):
    """Extrae el usuario desde un nombre con formato 'A_nacho_0001.jpg'."""
    partes = nombre_archivo.split("_")
    return partes[1] if len(partes) >= 3 else "desconocido"


def invertir_dataset():
    """
    Crea una copia invertida horizontalmente (efecto espejo, simulando la otra mano)
    de cada imagen original en dataset/A, E, I, O, U y la registra en metadata/etiquetas.csv.
    Es seguro ejecutarlo varias veces: ignora imágenes que ya tienen su versión '_flip'.
    """
    os.makedirs(os.path.dirname(cfg.ARCHIVO_CSV), exist_ok=True)
    csv_existe = os.path.exists(cfg.ARCHIVO_CSV)
    filas_existentes = cargar_csv_existente()
    nuevas_filas_csv = []

    total_creadas = 0
    total_omitidas = 0

    print("=== Iniciando inversión horizontal del dataset (simulación mano contraria) ===")

    for vocal in cfg.VOCALES_VALIDAS:
        carpeta = os.path.join(cfg.CARPETA_DATASET, vocal)
        if not os.path.exists(carpeta):
            continue

        archivos = sorted(os.listdir(carpeta))
        creadas_vocal = 0
        omitidas_vocal = 0

        for archivo in archivos:
            if not archivo.lower().endswith(".jpg"):
                continue

            nombre_base, extension = os.path.splitext(archivo)

            # No volver a invertir imágenes que ya son invertidas
            if nombre_base.endswith(SUFIJO_FLIP):
                continue

            nombre_flip = f"{nombre_base}{SUFIJO_FLIP}{extension}"
            ruta_original = os.path.join(carpeta, archivo)
            ruta_flip = os.path.join(carpeta, nombre_flip)

            if os.path.exists(ruta_flip):
                omitidas_vocal += 1
            else:
                imagen = cv2.imread(ruta_original)
                if imagen is None:
                    print(f"[AVISO] No se pudo leer: {ruta_original}")
                    continue

                # flipCode=1 -> inversión horizontal (espejo izquierda <-> derecha)
                imagen_invertida = cv2.flip(imagen, 1)
                if cv2.imwrite(ruta_flip, imagen_invertida):
                    creadas_vocal += 1

            # Registrar en el CSV si aún no está anotada
            if nombre_flip not in filas_existentes:
                fila_orig = filas_existentes.get(archivo)
                if fila_orig:
                    usuario = fila_orig[2]
                    fecha_hora = fila_orig[3]
                    sesion = f"{fila_orig[4]}{SUFIJO_FLIP}"
                else:
                    usuario = inferir_usuario(archivo)
                    fecha_hora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    sesion = f"{usuario}_flip"

                nuevas_filas_csv.append([nombre_flip, vocal, usuario, fecha_hora, sesion])
                filas_existentes[nombre_flip] = True

        total_creadas += creadas_vocal
        total_omitidas += omitidas_vocal
        print(f"  Vocal {vocal}: +{creadas_vocal} nuevas invertidas | {omitidas_vocal} ya existían")

    # Escribir las nuevas filas en metadata/etiquetas.csv
    if nuevas_filas_csv:
        modo = "a" if csv_existe else "w"
        with open(cfg.ARCHIVO_CSV, mode=modo, newline="", encoding="utf-8") as f:
            escritor = csv.writer(f)
            if not csv_existe:
                escritor.writerow(["nombre_imagen", "etiqueta", "usuario", "fecha_hora", "sesion"])
            escritor.writerows(nuevas_filas_csv)

    print("=== Proceso finalizado ===")
    print(f"Total imágenes invertidas creadas: {total_creadas}")
    print(f"Total imágenes omitidas (ya existían): {total_omitidas}")
    print(f"Filas añadidas a {cfg.ARCHIVO_CSV}: {len(nuevas_filas_csv)}")


if __name__ == "__main__":
    invertir_dataset()
