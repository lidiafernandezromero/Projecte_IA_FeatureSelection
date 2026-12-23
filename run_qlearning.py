"""
Ejecuta Q-learning con las sondas candidatas y guarda los resultados.

Utilizamos los archivos generados por run_pipeline.py:
- results/candidates.csv
- results/correlacions_abs.csv

No es necesario volver a descargar los datos de GSE48350.

Ejecución:
    python run_qlearning.py --seeds 5 --episodes 5000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.filters import ConjuntCandidates
from src.objective import FuncioObjectiu
from src.qlearning import QLearning


def carregar_candidates(carpeta_resultados: Path) -> ConjuntCandidates:
    """Carga las sondas candidatas y sus correlaciones."""

    # Leemos las sondas candidatas con sus valores p y relevancias.
    candidatas = pd.read_csv(
        carpeta_resultados / "candidates.csv",
        index_col="sonda"
    )

    # Leemos la matriz de correlaciones absolutas entre sondas.
    correlaciones = pd.read_csv(
        carpeta_resultados / "correlacions_abs.csv",
        index_col=0
    )

    # Creamos el conjunto de candidatas que utilizará Q-learning.
    return ConjuntCandidates(
        sondes=list(candidatas.index),
        valors_p=candidatas["p"],
        rellevancia=candidatas["rellevancia"],
        corr_abs=correlaciones
    )


def main() -> None:

    # Definimos los parámetros que podemos indicar
    # al ejecutar el programa desde la terminal.
    parser = argparse.ArgumentParser()

    parser.add_argument("--res", default="results")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--lam", type=float, default=0.3)
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--eps-decay", type=float, default=0.995)

    # Si utilizamos --plot, guardamos las gráficas
    # del entrenamiento correspondiente a la primera semilla.
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Guarda results/qlearning_entrenament_llavor0.png"
    )

    argumentos = parser.parse_args()

    # Indicamos dónde están los archivos de entrada y salida.
    carpeta_resultados = Path(argumentos.res)

    # Creamos la función objetivo con las candidatas cargadas.
    funcion_objetivo = FuncioObjectiu(
        carregar_candidates(carpeta_resultados),
        lambda_redundancia=argumentos.lam,
        k=argumentos.k
    )

    # Guardaremos los resultados de cada ejecución y
    # las puntuaciones de la política durante el entrenamiento.
    resultados = []
    convergencia = []

    # Ejecutamos Q-learning varias veces, cambiando la semilla.
    # Así podemos comprobar si obtenemos resultados parecidos.
    for semilla in range(argumentos.seeds):

        # Creamos un agente nuevo para cada semilla.
        agente = QLearning(
            funcion_objetivo,
            alpha=argumentos.alpha,
            gamma=argumentos.gamma,
            epsilon_decay=argumentos.eps_decay,
            seed=semilla
        )

        # Entrenamos el agente y obtenemos las sondas seleccionadas.
        solucion = agente.seleccionar(
            episodes=argumentos.episodes
        )

        # Consultamos las métricas del entrenamiento.
        metricas = agente.getTrainingMetrics()

        # Guardamos los resultados de esta ejecución.
        resultados.append({
            "metode": "Q-learning",
            "llavor": semilla,
            "puntuacio": solucion.puntuacio,
            "rellevancia_mitjana": solucion.rellevancia_mitjana,
            "redundancia_mitjana": solucion.redundancia_mitjana,
            "temps_s": solucion.temps_s,
            "episodis": metricas["episodes"],
            "mida_taula_q": metricas["qtable_size"],
            "s_per_episodi": metricas["seconds_per_episode"],
            "sondes": ";".join(solucion.sondes),
        })

        # Guardamos la puntuación de la política greedy
        # en los episodios en los que se ha evaluado.
        for episodio, puntuacion in agente.policy_scores:
            convergencia.append({
                "llavor": semilla,
                "episodi": episodio,
                "puntuacio_politica": puntuacion
            })

        # Si se ha solicitado, guardamos las gráficas
        # del entrenamiento con la primera semilla (0).
        if argumentos.plot and semilla == 0:
            agente.plotTraining(
                path=str(
                    carpeta_resultados /
                    "qlearning_entrenament_llavor0.png"
                )
            )

    # ----------------------------------------------------------
    # GUARDAR RESULTADOS
    # ----------------------------------------------------------

    # Convertimos los resultados en una tabla.
    tabla_resultados = pd.DataFrame(resultados)

    # Guardamos las métricas de todas las ejecuciones.
    tabla_resultados.to_csv(
        carpeta_resultados / "qlearning.csv",
        index=False
    )

    # Guardamos los datos para estudiar la convergencia.
    pd.DataFrame(convergencia).to_csv(
        carpeta_resultados / "qlearning_convergencia.csv",
        index=False
    )

    # Mostramos un resumen por pantalla.
    # No incluimos las sondas para que la tabla sea más fácil de leer.
    print(
        tabla_resultados.drop(
            columns="sondes"
        ).round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()