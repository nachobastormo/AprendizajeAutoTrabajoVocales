"""Evaluación de las versiones de `cnn_propia`, mobilenetv2 y resnet50 por sesión, por vocal
y en el Test extra.

El Test de la v3 en adelante (y de mobilenetv2 y resnet50 v3) son dos sesiones: jose_162002,
casi gemela de una sesión de Train grabada 10 minutos antes, y luis_110552, la cifra honesta.
Este script las separa y mide además las sesiones de nacho del 18/12 (`SESIONES_EXTRA` de
`config/cnn_propia.py`), que no entran en ningún reparto y sirven de Test a ciegas para todas
las versiones.

Escribe en `resultados/evaluacion/sesiones/`:
- `tabla_versiones.csv`: una fila por versión con su Test, las dos sesiones, la de luis por
  vocal, los errores con más de un 90% de confianza y el Test extra. Las columnas de sesión
  quedan vacías en las versiones cuyo Test no son esas dos sesiones (repartos por fotos o
  con una persona fuera).
- `matrices_luis.csv`: matriz de confusión de la sesión de luis de cada versión.
- `umbral.csv` (con `--umbral`): qué parte de los aciertos y de los fallos pasa cada umbral
  de confianza, en Test + Test extra. De ahí sale `UMBRAL_CONFIANZA` de la demo.

Uso desde la raíz del proyecto (con `.venv` activado):
    python src/evaluacion/evaluar_sesiones.py
    python src/evaluacion/evaluar_sesiones.py --versiones 4 5 --umbral
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

import keras  # noqa: E402

from config import cnn_propia as cfg_cnn  # noqa: E402
from config import entrenamiento as cfg  # noqa: E402
from src import versiones  # noqa: E402
from src.entrenamiento.data_pipeline import CARPETAS_IMAGEN, leer_etiquetas, predecir  # noqa: E402

VOCALES = list(cfg.VOCALES_VALIDAS)
CARPETA_SALIDA = RAIZ_PROYECTO / cfg.CARPETA_EVALUACION / "sesiones"
JOSE, LUIS = cfg_cnn.SESIONES_TEST
UMBRALES = (0.6, 0.7, 0.8, 0.9)


def fotos_extra(etiquetas: pd.DataFrame) -> pd.DataFrame:
    """Fotos de las sesiones extra, sin las mal etiquetadas."""
    extra = etiquetas[etiquetas["sesion_base"].isin(cfg_cnn.SESIONES_EXTRA) & ~etiquetas["excluida"]]
    return extra.sort_values("nombre_imagen").reset_index(drop=True)


def nombre_fila(clave: str, version: int) -> str:
    """`v5` para cnn_propia y `mobilenetv2 v3` para los demás modelos."""
    return f"v{version}" if clave == "cnn_propia" else f"{clave} v{version}"


def predicciones_version(
    clave: str, version: int, etiquetas: pd.DataFrame, extra: pd.DataFrame
) -> dict:
    """Probabilidades de una versión en su Test y en el Test extra, con sus etiquetas."""
    nombre = nombre_fila(clave, version)
    datos = versiones.configuracion_datos(clave, version)
    modelo = keras.models.load_model(versiones.ruta_modelo(clave, version), compile=False)
    split = pd.read_csv(RAIZ_PROYECTO / datos["archivo_splits"])
    if split["nombre_imagen"].isin(extra["nombre_imagen"]).any():
        raise SystemExit(f"{nombre} tiene fotos de las sesiones extra en su reparto: no valen como Test a ciegas.")

    test = (
        split[split["split"] == "test"]
        .merge(etiquetas[["nombre_imagen", "sesion_base"]], on="nombre_imagen")
        .sort_values("nombre_imagen")
        .reset_index(drop=True)
    )
    rutas_extra = [
        RAIZ_PROYECTO / CARPETAS_IMAGEN[datos["imagen"]] / e / n
        for e, n in zip(extra["etiqueta"], extra["nombre_imagen"])
    ]
    # En dataset_derivados/sin_fondo/ faltan las fotos en las que MediaPipe no encontró la mano.
    existe = np.array([r.exists() for r in rutas_extra])
    return {
        "nombre": nombre,
        "imagen": datos["imagen"],
        "test": test,
        "p_test": predecir(modelo, [RAIZ_PROYECTO / r for r in test["ruta_relativa"]], datos["tamano"], clave),
        "extra": extra[existe].reset_index(drop=True),
        "p_extra": predecir(modelo, [r for r, e in zip(rutas_extra, existe) if e], datos["tamano"], clave),
    }


def fila_resumen(nombre: str, imagen: str, r: dict) -> tuple[dict, pd.DataFrame | None]:
    test, extra = r["test"], r["extra"]
    y = test["clase_id"].to_numpy()
    pred = r["p_test"].argmax(1)
    ok = pred == y
    y_extra = extra["etiqueta"].map({c: i for i, c in enumerate(VOCALES)}).to_numpy()
    ok_extra = r["p_extra"].argmax(1) == y_extra
    sesion_extra = extra["sesion_base"].to_numpy()

    fila = {"version": nombre, "imagen": imagen, "test": ok.mean() * 100}
    matriz = None
    if set(test["sesion_base"]) == {JOSE, LUIS}:
        jose = (test["sesion_base"] == JOSE).to_numpy()
        luis = ~jose
        fila["jose_162002"] = ok[jose].mean() * 100
        fila["luis_110552"] = ok[luis].mean() * 100
        for i, c in enumerate(VOCALES):
            fila[f"luis_{c}"] = ok[luis & (y == i)].mean() * 100
        fila["errores"] = int((~ok).sum())
        fila["errores_confianza_90"] = int((~ok & (r["p_test"].max(1) > 0.9)).sum())
        matriz = pd.crosstab(
            pd.Categorical(np.array(VOCALES)[y[luis]], VOCALES),
            pd.Categorical(np.array(VOCALES)[pred[luis]], VOCALES),
            dropna=False,
        )
        matriz.index.name, matriz.columns.name = "real", "predicha"
    fila["extra"] = ok_extra.mean() * 100
    for sesion in cfg_cnn.SESIONES_EXTRA:
        fila[f"extra_{sesion[-6:]}"] = ok_extra[sesion_extra == sesion].mean() * 100
    fila["fotos_extra"] = len(extra)
    return fila, matriz


def tabla_umbral(nombre: str, r: dict) -> pd.DataFrame:
    p = np.concatenate([r["p_test"], r["p_extra"]])
    y = np.concatenate([
        r["test"]["clase_id"].to_numpy(),
        r["extra"]["etiqueta"].map({c: i for i, c in enumerate(VOCALES)}).to_numpy(),
    ])
    ok = p.argmax(1) == y
    filas = []
    for umbral in UMBRALES:
        pasa = p.max(1) >= umbral
        filas.append({
            "version": nombre,
            "umbral": umbral,
            "se_muestra_pct": pasa.mean() * 100,
            "aciertos_mostrados_pct": (ok & pasa).sum() / ok.sum() * 100,
            "fallos_que_pasan": int((~ok & pasa).sum()),
            "fallos": int((~ok).sum()),
            "acierto_de_lo_mostrado_pct": ok[pasa].mean() * 100,
        })
    return pd.DataFrame(filas)


def parsear_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluación por sesión y en el Test extra.")
    parser.add_argument("--versiones", type=int, nargs="+", default=None,
                        help="Versiones de cnn_propia a evaluar (por defecto, todas las completas).")
    parser.add_argument("--sin-tl", action="store_true",
                        help="No evaluar mobilenetv2 ni resnet50 (por defecto, todas sus versiones completas).")
    parser.add_argument("--umbral", action="store_true", help="Escribe umbral.csv.")
    return parser.parse_args()


def main() -> None:
    args = parsear_argumentos()
    lista_cnn = args.versiones or versiones.versiones_completas("cnn_propia")
    lista = [("cnn_propia", v) for v in lista_cnn]
    if not args.sin_tl:
        lista += [(m, v) for m in ("mobilenetv2", "resnet50") for v in versiones.versiones_completas(m)]
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    etiquetas = leer_etiquetas()
    extra = fotos_extra(etiquetas)

    filas, matrices, umbrales = [], [], []
    for clave, v in lista:
        nombre = nombre_fila(clave, v)
        print(f"Evaluando {clave} v{v}...", flush=True)
        r = predicciones_version(clave, v, etiquetas, extra)
        fila, matriz = fila_resumen(nombre, r["imagen"], r)
        filas.append(fila)
        if matriz is not None:
            matrices.append(matriz.reset_index().assign(version=nombre))
        if args.umbral:
            umbrales.append(tabla_umbral(nombre, r))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    tabla = pd.DataFrame(filas).round(2)
    tabla.to_csv(CARPETA_SALIDA / "tabla_versiones.csv", index=False)
    print("\n" + tabla.to_string(index=False))
    if matrices:
        pd.concat(matrices).to_csv(CARPETA_SALIDA / "matrices_luis.csv", index=False)

    if umbrales:
        tabla_u = pd.concat(umbrales).round(2)
        tabla_u.to_csv(CARPETA_SALIDA / "umbral.csv", index=False)
        print("\n" + tabla_u.to_string(index=False))
    print(f"\nGuardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
