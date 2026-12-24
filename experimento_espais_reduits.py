"""
Experimentos de Q-learning con diferentes tamaños del espacio de búsqueda.

Comparamos tres escenarios para ver cómo cambia el comportamiento
del algoritmo según el número de sondas candidatas.

Guardamos:
- Una gráfica comparando la convergencia de los tres escenarios.
- Una gráfica del entrenamiento de cada escenario.
- Un CSV con las puntuaciones de la política greedy.
- Un CSV con los resultados finales.
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.filters import ConjuntCandidates
from src.objective import FuncioObjectiu
from src.qlearning import QLearning


# ---------------------------------------------------------
# CONFIGURACIÓN DE LOS EXPERIMENTOS
# ---------------------------------------------------------

# Carpeta donde guardaremos los resultados.
RESULTADOS = Path("results/espais_reduits")
RESULTADOS.mkdir(parents=True, exist_ok=True)

# Utilizamos los mismos parámetros en los tres escenarios.
EPISODIOS = 3000
ALPHA = 1.0
GAMMA = 0.95
EPSILON_DECAY = 0.995
LAMBDA = 0.3
SEMILLA = 0

# Probamos diferentes números de candidatas y sondas a seleccionar.
ESCENARIOS = [
    {"candidatas": 8, "k": 3},
    {"candidatas": 12, "k": 4},
    {"candidatas": 50, "k": 10},
]


# ---------------------------------------------------------
# GENERACIÓN DE DATOS SINTÉTICOS
# ---------------------------------------------------------

def crear_candidatas(numero_sondas, semilla=0):
    """Genera un conjunto de sondas sintéticas para las pruebas."""

    # Fijamos la semilla para obtener siempre los mismos datos.
    generador = np.random.default_rng(semilla)

    # Creamos los nombres de las sondas: s0, s1, s2...
    sondas = [
        f"s{i}"
        for i in range(numero_sondas)
    ]

    # Generamos datos aleatorios y calculamos las correlaciones
    # absolutas entre las sondas.
    datos = generador.normal(
        size=(numero_sondas, numero_sondas)
    )

    correlaciones = pd.DataFrame(
        np.abs(np.corrcoef(datos)),
        index=sondas,
        columns=sondas
    )

    # Asignamos relevancias entre 1 y 0, de mayor a menor.
    relevancias = pd.Series(
        np.linspace(1, 0, numero_sondas),
        index=sondas
    )

    # Creamos el conjunto de candidatas con sus relevancias
    # y la matriz de correlaciones.
    return ConjuntCandidates(
        sondes=sondas,
        valors_p=relevancias.copy(),
        rellevancia=relevancias,
        corr_abs=correlaciones
    )


# ---------------------------------------------------------
# EJECUCIÓN DE LOS EXPERIMENTOS
# ---------------------------------------------------------

# Guardaremos la evolución del entrenamiento y los resultados finales.
datos_convergencia = []
resultados_finales = []

for escenario in ESCENARIOS:

    numero_sondas = escenario["candidatas"]
    k = escenario["k"]

    print(
        f"\nEjecutando escenario: {numero_sondas} candidatas, K={k}"
    )

    # Generamos las sondas del escenario actual.
    candidatas = crear_candidatas(
        numero_sondas,
        semilla=SEMILLA
    )

    # Creamos la función objetivo con el número de sondas
    # que queremos seleccionar en este escenario.
    funcion_objetivo = FuncioObjectiu(
        candidatas,
        lambda_redundancia=LAMBDA,
        k=k
    )

    # Creamos el agente con los mismos parámetros
    # para poder comparar los tres escenarios.
    agente = QLearning(
        funcion_objetivo,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon_decay=EPSILON_DECAY,
        seed=SEMILLA
    )

    # Entrenamos el agente y evaluamos la política cada 50 episodios.
    solucion = agente.seleccionar(
        episodes=EPISODIOS,
        eval_every=50
    )

    # Guardamos las gráficas individuales del entrenamiento.
    agente.plotTraining(
        path=str(
            RESULTADOS / f"entrenament_{numero_sondas}_candidates.png"
        )
    )

    # Guardamos las puntuaciones de la política greedy
    # para comparar después la convergencia de los escenarios.
    for episodio, puntuacion in agente.policy_scores:

        datos_convergencia.append({
            "candidates": numero_sondas,
            "k": k,
            "episodi": episodio,
            "puntuacio": puntuacion
        })

    # -----------------------------------------------------
    # CÁLCULO DE LA PUNTUACIÓN ÓPTIMA
    # -----------------------------------------------------

    # Solo buscamos el óptimo exacto en los escenarios pequeños,
    # porque con muchas sondas habría demasiadas combinaciones.
    puntuacion_optima = np.nan

    if numero_sondas <= 12:

        # Probamos todas las combinaciones posibles de k sondas
        # y nos quedamos con la que obtiene mayor puntuación.
        puntuacion_optima = max(
            funcion_objetivo.puntuacio(combinacion)
            for combinacion in combinations(candidatas.sondes, k)
        )

    # Guardamos los resultados finales del escenario.
    resultados_finales.append({
        "candidates": numero_sondas,
        "k": k,
        "episodis": EPISODIOS,
        "puntuacio_qlearning": solucion.puntuacio,
        "puntuacio_optima": puntuacion_optima,
        "temps_s": solucion.temps_s,
        "mida_taula_q": len(agente.Q)
    })

    # Mostramos las puntuaciones obtenidas.
    print(f"Puntuación Q-learning: {solucion.puntuacio:.4f}")

    if not np.isnan(puntuacion_optima):
        print(f"Puntuación óptima: {puntuacion_optima:.4f}")
    else:
        print("Puntuación óptima: no calculada (espacio demasiado grande)")


# ---------------------------------------------------------
# GUARDAR RESULTADOS EN CSV
# ---------------------------------------------------------

# Convertimos los resultados en tablas.
tabla_convergencia = pd.DataFrame(datos_convergencia)
tabla_resultados = pd.DataFrame(resultados_finales)

# Guardamos las puntuaciones de la política greedy.
tabla_convergencia.to_csv(
    RESULTADOS / "convergencia_espais_reduits.csv",
    index=False
)

# Guardamos las métricas finales de cada escenario.
tabla_resultados.to_csv(
    RESULTADOS / "resum_espais_reduits.csv",
    index=False
)


# ---------------------------------------------------------
# GRÁFICA COMPARATIVA DE CONVERGENCIA
# ---------------------------------------------------------

# Creamos una gráfica para comparar la evolución
# de la política greedy en los tres escenarios.
plt.figure(figsize=(10, 6))

for numero_sondas in sorted(tabla_convergencia["candidates"].unique()):

    # Seleccionamos los datos del escenario actual.
    datos_escenario = tabla_convergencia[
        tabla_convergencia["candidates"] == numero_sondas
    ]

    # Dibujamos la evolución de su puntuación.
    plt.plot(
        datos_escenario["episodi"],
        datos_escenario["puntuacio"],
        marker="o",
        markersize=2,
        label=f"{numero_sondas} candidatas"
    )

plt.xlabel("Episodios")
plt.ylabel("Puntuación de la política greedy")
plt.title("Convergencia de Q-learning en diferentes espacios de búsqueda")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Guardamos la gráfica comparativa.
plt.savefig(
    RESULTADOS / "comparacio_espais_reduits.png",
    dpi=300
)

plt.close()


# ---------------------------------------------------------
# RESUMEN FINAL
# ---------------------------------------------------------

print("\nExperimentos finalizados.")
print(f"Resultados guardados en: {RESULTADOS}")

print("\nResumen:")
print(tabla_resultados.round(4).to_string(index=False))