"""
Análisis de los resultados de Q-learning.

Utilizamos los archivos generados por run_qlearning.py para
estudiar la calidad de las selecciones, comprobar si los resultados
cambian según la semilla y analizar la convergencia del agente.

Ejecución:
    python analisi_qlearning.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


def jaccard(conjunto1: set[str], conjunto2: set[str]) -> float:
    """
    Calcula cuánto se parecen dos conjuntos de sondas.

    Devuelve un valor entre 0 y 1:
    0 significa que no comparten ninguna sonda.
    1 significa que contienen exactamente las mismas sondas.
    """
    return len(conjunto1 & conjunto2) / len(conjunto1 | conjunto2)


def main() -> None:

    # Indicamos la carpeta donde están guardados los resultados.
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", default="results")
    argumentos = parser.parse_args()

    carpeta_resultados = Path(argumentos.res)

    # Leemos los resultados del entrenamiento y la convergencia.
    resultados = pd.read_csv(carpeta_resultados / "qlearning.csv")
    convergencia = pd.read_csv(
        carpeta_resultados / "qlearning_convergencia.csv"
    )

    # ----------------------------------------------------------
    # CALIDAD DE LOS RESULTADOS
    # ----------------------------------------------------------

    # Calculamos la puntuación media, la desviación típica
    # y los valores mínimo y máximo de las distintas ejecuciones.
    print(
        "Puntuación:",
        resultados.puntuacio.agg(
            ["mean", "std", "min", "max"]
        ).round(4).to_dict()
    )

    # Calculamos el tamaño medio de la tabla Q.
    print(
        "Tamaño medio de la tabla Q:",
        round(resultados.mida_taula_q.mean())
    )

    # Calculamos el tiempo medio de entrenamiento.
    print(
        "Tiempo medio (s):",
        round(resultados.temps_s.mean(), 2)
    )

    # ----------------------------------------------------------
    # ESTABILIDAD ENTRE SEMILLAS
    # ----------------------------------------------------------

    # Convertimos las sondas seleccionadas en cada ejecución
    # en conjuntos para poder compararlas.
    conjuntos = [
        set(sondas.split(";"))
        for sondas in resultados.sondes
    ]

    # Calculamos Jaccard para cada pareja de ejecuciones.
    # Así vemos cuánto se parecen las selecciones obtenidas
    # utilizando diferentes semillas.
    valores_jaccard = [
        jaccard(conjunto1, conjunto2)
        for conjunto1, conjunto2 in combinations(conjuntos, 2)
    ]

    print(
        f"\nJaccard entre semillas: "
        f"media={np.mean(valores_jaccard):.3f} "
        f"min={min(valores_jaccard):.3f} "
        f"max={max(valores_jaccard):.3f}"
    )

    # Contamos cuántas veces aparece cada sonda
    # entre todas las selecciones.
    frecuencia = Counter(
        sonda
        for conjunto in conjuntos
        for sonda in conjunto
    )

    numero_semillas = len(conjuntos)

    # Número total de sondas diferentes que se han seleccionado.
    print(
        "Sondas diferentes seleccionadas:",
        len(frecuencia)
    )

    # Contamos cuántas sondas aparecen en todas las ejecuciones.
    print(
        f"Sondas seleccionadas en las {numero_semillas} semillas:",
        sum(
            veces == numero_semillas
            for veces in frecuencia.values()
        )
    )

    # ----------------------------------------------------------
    # CONVERGENCIA DEL AGENTE
    # ----------------------------------------------------------

    # Dividimos el entrenamiento en tres tramos de episodios
    # para comparar cómo evoluciona la puntuación de la política greedy.
    convergencia["tram"] = pd.cut(
        convergencia.episodi,
        [0, 1000, 2500, convergencia.episodi.max()]
    )

    # Calculamos la puntuación media y la desviación típica
    # de la política greedy en cada tramo.
    print("\nPuntuación de la política greedy por tramos de episodios:")

    print(
        convergencia.groupby(
            "tram",
            observed=True
        ).puntuacio_politica.agg(
            ["mean", "std"]
        ).round(4)
    )


if __name__ == "__main__":
    main()