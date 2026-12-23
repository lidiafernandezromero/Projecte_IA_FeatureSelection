
"""
Ejecuta los experimentos de Q-learning de forma interactiva.

Experimentos:
1. Alpha
2. Gamma
3. Epsilon decay
4. Diferentes semillas
5. Lambda
6. k

Los resultados se guardan en:
    results/experimentos/

No modifica run_qlearning.py ni src/qlearning.py.

Ejecución:
    python experimentos_qlearning.py

Opcional:
    python experimentos_qlearning.py --episodes 5000 --seeds 10
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


# ----------------------------------------------------------
# CONFIGURACIÓN INICIAL
# ----------------------------------------------------------

ALPHAS = [0.1, 0.5, 1.0]
GAMMAS = [0.5, 0.8, 0.95, 0.99]
EPSILONS = [0.99, 0.995, 0.999]
LAMBDAS = [0.1, 0.3, 0.5, 0.7, 0.9]
KS = [5, 10, 15, 20]


# ----------------------------------------------------------
# FUNCIONES AUXILIARES
# ----------------------------------------------------------

def compilar_proyecto(raiz: Path) -> None:
    """Comprueba que los archivos principales compilan."""

    archivos = [
        raiz / "src" / "qlearning.py",
        raiz / "run_qlearning.py",
        raiz / "experimentos_qlearning.py",
    ]

    print("\nComprobando la compilación...")

    for archivo in archivos:
        if not archivo.exists():
            raise FileNotFoundError(
                f"No se encuentra el archivo: {archivo}"
            )

        resultado = subprocess.run(
            [
                sys.executable,
                "-m",
                "py_compile",
                str(archivo)
            ],
            cwd=raiz
        )

        if resultado.returncode != 0:
            raise RuntimeError(
                f"Error de compilación en {archivo}"
            )

        print(f"OK: {archivo.name}")

    print("\nCompilación correcta.")


def pedir_float(mensaje: str, valor_defecto: float) -> float:
    """Pregunta un valor decimal y valida la respuesta."""

    while True:
        respuesta = input(
            f"{mensaje} [{valor_defecto}]: "
        ).strip()

        if respuesta == "":
            return valor_defecto

        try:
            return float(respuesta.replace(",", "."))
        except ValueError:
            print("Introduce un número válido.")


def pedir_int(mensaje: str, valor_defecto: int) -> int:
    """Pregunta un número entero y valida la respuesta."""

    while True:
        respuesta = input(
            f"{mensaje} [{valor_defecto}]: "
        ).strip()

        if respuesta == "":
            return valor_defecto

        try:
            valor = int(respuesta)
            if valor <= 0:
                raise ValueError
            return valor
        except ValueError:
            print("Introduce un entero positivo.")


def crear_nombre(valor: float | int) -> str:
    """Convierte un valor en un nombre válido para una carpeta."""

    return str(valor).replace(".", "_")


def ejecutar_experimento(
    raiz: Path,
    carpeta_entrada: Path,
    carpeta_salida: Path,
    alpha: float,
    gamma: float,
    epsilon: float,
    lam: float,
    k: int,
    episodes: int,
    seeds: int,
) -> None:
    """
    Ejecuta run_qlearning.py con una configuración concreta.

    Copia los archivos de entrada a la carpeta del experimento
    para que run_qlearning.py pueda leerlos y guardar allí
    los resultados.
    """

    carpeta_salida.mkdir(parents=True, exist_ok=True)

    # Comprobamos que existen los archivos necesarios.
    archivos_entrada = [
        "candidates.csv",
        "correlacions_abs.csv"
    ]

    for nombre in archivos_entrada:
        origen = carpeta_entrada / nombre

        if not origen.exists():
            raise FileNotFoundError(
                f"No se encuentra el archivo necesario: {origen}"
            )

        shutil.copy2(
            origen,
            carpeta_salida / nombre
        )

    # Guardamos la configuración utilizada.
    configuracion = {
        "alpha": alpha,
        "gamma": gamma,
        "epsilon_decay": epsilon,
        "lambda": lam,
        "k": k,
        "episodes": episodes,
        "seeds": seeds,
    }

    with open(
        carpeta_salida / "configuracion.json",
        "w",
        encoding="utf-8"
    ) as archivo:
        json.dump(
            configuracion,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    # Ejecutamos el programa original.
    comando = [
        sys.executable,
        str(raiz / "run_qlearning.py"),
        "--res", str(carpeta_salida),
        "--alpha", str(alpha),
        "--gamma", str(gamma),
        "--eps-decay", str(epsilon),
        "--lam", str(lam),
        "--k", str(k),
        "--episodes", str(episodes),
        "--seeds", str(seeds),
        "--plot",
    ]

    print("\nConfiguración del experimento:")
    print(json.dumps(configuracion, indent=4))

    print("\nEjecutando Q-learning...")

    subprocess.run(
        comando,
        cwd=raiz,
        check=True
    )

    print(f"\nResultados guardados en: {carpeta_salida}")


def ejecutar_bloque(
    raiz: Path,
    entrada: Path,
    carpeta_base: Path,
    nombre: str,
    valores: list[float | int],
    parametro: str,
    alpha: float,
    gamma: float,
    epsilon: float,
    lam: float,
    k: int,
    episodes: int,
    seeds: int,
) -> None:
    """Ejecuta todas las variantes de un parámetro."""

    print("\n" + "=" * 60)
    print(f"EXPERIMENTO: {nombre.upper()}")
    print("=" * 60)

    for valor in valores:

        print(f"\nProbando {parametro} = {valor}")

        nuevos = {
            "alpha": alpha,
            "gamma": gamma,
            "epsilon": epsilon,
            "lambda": lam,
            "k": k,
        }

        nuevos[parametro] = valor

        carpeta = (
            carpeta_base /
            nombre /
            f"{parametro}_{crear_nombre(valor)}"
        )

        ejecutar_experimento(
            raiz=raiz,
            carpeta_entrada=entrada,
            carpeta_salida=carpeta,
            alpha=nuevos["alpha"],
            gamma=nuevos["gamma"],
            epsilon=nuevos["epsilon"],
            lam=nuevos["lambda"],
            k=nuevos["k"],
            episodes=episodes,
            seeds=seeds,
        )


# ----------------------------------------------------------
# PROGRAMA PRINCIPAL
# ----------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--res",
        default="results",
        help="Carpeta donde están candidates.csv y correlacions_abs.csv"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=5000
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="Número de semillas para los experimentos de parámetros"
    )

    argumentos = parser.parse_args()

    raiz = Path(__file__).resolve().parent
    entrada = (raiz / argumentos.res).resolve()

    carpeta_base = entrada / "experimentos"

    # Parámetros originales.
    alpha = 1.0
    gamma = 0.95
    epsilon = 0.995
    lam = 0.3
    k = 10

    episodes = argumentos.episodes
    seeds = argumentos.seeds

    # ------------------------------------------------------
    # COMPILACIÓN
    # ------------------------------------------------------

    compilar_proyecto(raiz)

    if not (entrada / "candidates.csv").exists():
        raise FileNotFoundError(
            f"No se encuentra candidates.csv en {entrada}"
        )

    if not (entrada / "correlacions_abs.csv").exists():
        raise FileNotFoundError(
            f"No se encuentra correlacions_abs.csv en {entrada}"
        )

    carpeta_base.mkdir(parents=True, exist_ok=True)

    print("\nINICIO DE LOS EXPERIMENTOS DE Q-LEARNING")
    print(f"Resultados: {carpeta_base}")

    # ------------------------------------------------------
    # 1. EXPERIMENTO ALPHA
    # ------------------------------------------------------

    ejecutar_bloque(
        raiz, entrada, carpeta_base,
        "alpha", ALPHAS, "alpha",
        alpha, gamma, epsilon, lam, k,
        episodes, seeds
    )

    print("\n" + "=" * 60)
    print("FIN DEL EXPERIMENTO ALPHA")
    print("=" * 60)

    alpha = pedir_float(
        "¿Qué valor de ALPHA quieres fijar?",
        alpha
    )

    epsilon = pedir_float(
        "¿Qué valor de EPSILON DECAY quieres fijar para gamma?",
        epsilon
    )

    # ------------------------------------------------------
    # 2. EXPERIMENTO GAMMA
    # ------------------------------------------------------

    ejecutar_bloque(
        raiz, entrada, carpeta_base,
        "gamma", GAMMAS, "gamma",
        alpha, gamma, epsilon, lam, k,
        episodes, seeds
    )

    print("\nFIN DEL EXPERIMENTO GAMMA")

    gamma = pedir_float(
        "¿Qué valor de GAMMA quieres fijar?",
        gamma
    )

    alpha = pedir_float(
        "Confirma el ALPHA fijado",
        alpha
    )

    # ------------------------------------------------------
    # 3. EXPERIMENTO EPSILON
    # ------------------------------------------------------

    ejecutar_bloque(
        raiz, entrada, carpeta_base,
        "epsilon", EPSILONS, "epsilon",
        alpha, gamma, epsilon, lam, k,
        episodes, seeds
    )

    print("\nFIN DEL EXPERIMENTO EPSILON")

    epsilon = pedir_float(
        "¿Qué EPSILON DECAY quieres fijar?",
        epsilon
    )

    # ------------------------------------------------------
    # 4. EXPERIMENTO SEMILLAS
    # ------------------------------------------------------

    print("\n" + "=" * 60)
    print("EXPERIMENTO DE DIFERENTES SEMILLAS")
    print("=" * 60)

    numero_semillas = pedir_int(
        "¿Cuántas semillas quieres probar?",
        20
    )

    carpeta_semillas = carpeta_base / "semillas"

    ejecutar_experimento(
        raiz=raiz,
        carpeta_entrada=entrada,
        carpeta_salida=carpeta_semillas,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        lam=lam,
        k=k,
        episodes=episodes,
        seeds=numero_semillas,
    )

    # ------------------------------------------------------
    # 5. EXPERIMENTO LAMBDA
    # ------------------------------------------------------

    print("\nFIN DEL EXPERIMENTO DE SEMILLAS")

    k = pedir_int(
        "¿Qué valor de K quieres mantener fijo para lambda?",
        k
    )

    ejecutar_bloque(
        raiz, entrada, carpeta_base,
        "lambda", LAMBDAS, "lambda",
        alpha, gamma, epsilon, lam, k,
        episodes, seeds
    )

    print("\nFIN DEL EXPERIMENTO LAMBDA")

    lam = pedir_float(
        "¿Qué valor de LAMBDA quieres fijar?",
        lam
    )

    # ------------------------------------------------------
    # 6. EXPERIMENTO K
    # ------------------------------------------------------

    print("\n" + "=" * 60)
    print("EXPERIMENTO DE DIFERENTES K")
    print("=" * 60)

    lam = pedir_float(
        "Confirma el LAMBDA que quieres utilizar para probar K",
        lam
    )

    ejecutar_bloque(
        raiz, entrada, carpeta_base,
        "k", KS, "k",
        alpha, gamma, epsilon, lam, k,
        episodes, seeds
    )

    # ------------------------------------------------------
    # FINAL
    # ------------------------------------------------------

    print("\n" + "=" * 60)
    print("TODOS LOS EXPERIMENTOS HAN TERMINADO")
    print("=" * 60)

    print(f"\nResultados guardados en:\n{carpeta_base}")

    print("\nConfiguración final utilizada:")
    print(f"Alpha: {alpha}")
    print(f"Gamma: {gamma}")
    print(f"Epsilon decay: {epsilon}")
    print(f"Lambda: {lam}")
    print(f"k: {k}")


if __name__ == "__main__":
    main()
