"""
Q-learning tabular para seleccionar sondas de expresión génica (objetivo 5).

El algoritmo empieza sin ninguna sonda seleccionada y va añadiendo
una en cada paso hasta llegar a las k sondas que necesitamos.

Cada estado guarda las sondas seleccionadas hasta ese momento.
Las acciones disponibles son las sondas que todavía no hemos elegido.

Para calcular las recompensas utilizamos la misma función objetivo
que el resto de algoritmos del grupo (A* y baselines). Así podemos
comparar los resultados utilizando exactamente el mismo criterio.

La recompensa de cada acción es el negativo de su coste.
Al terminar un episodio, la recompensa acumulada equivale a
la puntuación de la selección menos 1.
"""

from __future__ import annotations

import random
import time
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt


from .baselines import Solucio
from .objective import FuncioObjectiu

# Un estado contiene las sondas que hemos seleccionado.
# Usamos frozenset porque no se puede modificar y permite
# utilizar el estado como clave de la tabla Q.
State = FrozenSet[str]

# Cada entrada de la tabla Q identifica un estado y una acción.
QKey = Tuple[State, str]


class QLearning:
    """
    Implementación de Q-learning para seleccionar un conjunto de sondas.

    Parámetros
    ----------
    fo : FuncioObjectiu
        Función objetivo compartida con los demás algoritmos.
        Contiene las sondas candidatas, sus relevancias,
        las correlaciones y los datos necesarios para evaluarlas.

    alpha : float, default=1.0
        Tasa de aprendizaje. Indica cuánto modificamos los valores Q
        cuando obtenemos una nueva recompensa.

    gamma : float, default=0.95
        Factor de descuento. Determina cuánto tenemos en cuenta
        las recompensas que podemos obtener en los siguientes pasos.

    epsilon : float, default=1.0
        Probabilidad inicial de elegir una acción aleatoria.
        Empezamos explorando para conocer distintas combinaciones.

    epsilon_min : float, default=0.01
        Probabilidad mínima de exploración.

    epsilon_decay : float, default=0.995
        Factor que utilizamos para reducir epsilon después
        de cada episodio.

    seed : int or None
        Semilla aleatoria para poder repetir los experimentos.
    """

    def __init__(
        self,
        fo: FuncioObjectiu,
        alpha: float = 1.0,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        seed: Optional[int] = None,
    ):
        # Comprobamos que los parámetros estén dentro de los
        # intervalos permitidos antes de empezar.
        if not 0 < alpha <= 1:
            raise ValueError("alpha debe estar en el intervalo (0, 1].")

        if not 0 <= gamma <= 1:
            raise ValueError("gamma debe estar en el intervalo [0, 1].")

        if not 0 <= epsilon <= 1 or not 0 <= epsilon_min <= 1:
            raise ValueError("epsilon y epsilon_min deben estar entre 0 y 1.")

        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay debe estar en el intervalo (0, 1].")

        # Guardamos la función objetivo y las sondas candidatas.
        self.fo = fo

        # Las sondas son los identificadores (str) de ConjuntCandidates.
        self.sondas: List[str] = list(fo.cand.sondes)
        self.n_sondas = len(self.sondas)

        # Número de sondas que debe tener la selección final.
        self.k = fo.k

        # Relacionamos cada sonda con su posición en los arrays.
        # Esto nos permite acceder a sus datos más rápidamente.
        self._idx = {
            sonda: indice
            for indice, sonda in enumerate(self.sondas)
        }

        # Guardamos la relevancia y las correlaciones en arrays NumPy.
        # Así podemos calcular las recompensas más rápido, pero
        # seguimos utilizando la misma fórmula de la función objetivo.
        self._r = (
            fo.cand.rellevancia
            .loc[self.sondas]
            .to_numpy(dtype=float)
        )

        self._rho = (
            fo.cand.corr_abs
            .loc[self.sondas, self.sondas]
            .to_numpy(dtype=float)
        )

        # Parámetros del aprendizaje.
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        # Guardamos epsilon inicial para poder reiniciar
        # la exploración si volvemos a entrenar el agente.
        self.epsilon_initial = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.seed = seed

        # Tabla Q: guarda el valor aprendido para cada
        # combinación de estado y acción.
        self.Q: Dict[QKey, float] = {}

        # Datos que iremos guardando durante el entrenamiento
        # para analizar después cómo ha aprendido el agente.
        self.episode_rewards: List[float] = []
        self.q_deltas: List[float] = []
        self.qtable_sizes: List[int] = []
        self.epsilon_history: List[float] = []

        # Guardamos el episodio y la puntuación obtenida
        # siguiendo la mejor política conocida hasta ese momento.
        self.policy_scores: List[Tuple[int, float]] = []

        # Resultado final y tiempo de entrenamiento.
        self.selected_indices_: Optional[List[str]] = None
        self.training_time_: Optional[float] = None

        # Generador aleatorio propio del agente.
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------
    # ESTADOS Y ACCIONES
    # ------------------------------------------------------------------

    def getInitialState(self) -> State:
        """Devuelve el estado inicial, sin ninguna sonda seleccionada."""
        return frozenset()

    def isTerminalState(self, state: State) -> bool:
        """Comprueba si ya hemos seleccionado las k sondas."""
        return self.fo.es_terminal(state)

    def getPossibleActions(self, state: State) -> List[str]:
        """
        Devuelve las sondas que todavía podemos seleccionar.

        Una sonda que ya está en el estado no puede volver
        a elegirse, porque no queremos sondas repetidas.
        """
        return [s for s in self.sondas if s not in state]

    def getNextState(self, state: State, action: str) -> State:
        """
        Devuelve el nuevo estado después de seleccionar una sonda.

        No modificamos el estado anterior, sino que creamos otro
        que contiene las sondas anteriores más la nueva.
        """
        # Comprobamos que la sonda exista y que no esté repetida.
        if action in state or action not in self._idx:
            raise ValueError("La acción no es válida para el estado actual.")
        return state.union({action})

    # ------------------------------------------------------------------
    # RECOMPENSA Y TABLA Q
    # ------------------------------------------------------------------

    def _rewards(self, state: State) -> np.ndarray:
        """
        Calcula la recompensa de añadir cada sonda al estado actual.

        Utilizamos la misma fórmula que la función objetivo del grupo:
        recompensa = -coste.

        El coste tiene en cuenta dos aspectos:
        - La relevancia de la sonda.
        - Su redundancia respecto a las sondas ya seleccionadas.

        Buscamos sondas relevantes, pero evitando seleccionar
        varias que aporten información demasiado parecida.
        """
        # Obtenemos las posiciones de las sondas seleccionadas.
        indices_seleccionados = [
            self._idx[sonda]
            for sonda in state
        ]

        # Calculamos cuánto se correlaciona cada candidata
        # con las sondas que ya hemos seleccionado.
        #
        # Si todavía no hay ninguna, la redundancia es cero.
        if indices_seleccionados:
            redundancia = self._rho[
                :, indices_seleccionados
            ].sum(axis=1)
        else:
            redundancia = 0.0

        # Calculamos el coste combinando relevancia y redundancia.
        # Los pesos son los mismos que utiliza FuncioObjectiu.
        coste = (
            (1.0 - self._r) * self.fo._w_rel
            + self.fo.lam * self.fo._w_red * redundancia
        )

        # Como queremos minimizar el coste, utilizamos
        # su valor negativo como recompensa.
        return -coste

    def getReward(self, state: State, action: str) -> float:
        """
        Devuelve la recompensa de seleccionar una sonda concreta.

        Una sonda tendrá mejor recompensa cuanto más relevante
        sea y menos información repita respecto a las ya elegidas.
        """

        recompensas = self._rewards(state)

        indice_sonda = self._idx[action]

        return float(recompensas[indice_sonda])

    def getQValue(self, state: State, action: str) -> float:
        """
        Consulta el valor Q de una acción en un estado.

        Si todavía no hemos aprendido nada sobre esa combinación,
        devolvemos cero, que es el valor inicial de la tabla.
        """

        return self.Q.get((state, action), 0.0)

    def _qValues(self, state: State, actions: List[str]) -> List[float]:
        """
        Obtiene los valores Q de todas las acciones indicadas.
        """

        return [
            self.Q.get((state, accion), 0.0)
            for accion in actions
        ]

    def chooseAction(self, state: State, explore: bool = True) -> str:
        """
        Elige la siguiente sonda utilizando epsilon-greedy.

        Durante el entrenamiento podemos hacer dos cosas:

        - Explorar: seleccionar una sonda aleatoria.
        - Explotar: elegir una de las sondas con mayor valor Q.

        La probabilidad de explorar depende de epsilon.

        Si explore=False, no exploramos y utilizamos únicamente
        los valores aprendidos para tomar la decisión.
        """

        # Obtenemos las sondas que todavía podemos añadir.
        acciones = self.getPossibleActions(state)

        if not acciones:
            raise ValueError(
                "No hay acciones disponibles: el estado es terminal."
            )

        # Generamos un número aleatorio entre 0 y 1.
        # Si es menor que epsilon, exploramos.
        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(acciones)

        # Si no exploramos, consultamos los valores Q
        # de todas las acciones disponibles.
        valores_q = np.asarray(
            self._qValues(state, acciones)
        )

        # Buscamos el mayor valor Q.
        mejor_q = valores_q.max()

        # Puede haber varias acciones con valores Q prácticamente
        # iguales. Guardamos todas las que empatan con el máximo.
        mejores_acciones = [
            accion
            for accion, es_mejor in zip(
                acciones,
                np.isclose(valores_q, mejor_q)
            )
            if es_mejor
        ]

        # Si hay empate, elegimos aleatoriamente entre las mejores.
        return self.rng.choice(mejores_acciones)

    def updateQ(
        self,
        state: State,
        action: str,
        reward: float,
        next_state: State,
    ) -> float:
        """
        Actualiza el valor Q después de realizar una acción.

        Utilizamos la fórmula de Q-learning:

        Q_nuevo = Q_actual + alpha * (
            recompensa + gamma * mejor_Q_futuro - Q_actual
        )

        Así combinamos la recompensa que acabamos de recibir
        con lo que esperamos conseguir en los siguientes pasos.
        """

        # Consultamos el valor Q que teníamos antes.
        q_actual = self.getQValue(state, action)

        # Si ya hemos llegado a las k sondas, el episodio termina.
        # Por tanto, no hay más recompensas futuras.
        if self.isTerminalState(next_state):
            mejor_q_futuro = 0.0

        else:
            # Si todavía quedan sondas por seleccionar,
            # buscamos el mejor valor Q del siguiente estado.
            siguientes_acciones = self.getPossibleActions(next_state)

            mejor_q_futuro = max(
                self._qValues(next_state, siguientes_acciones),
                default=0.0
            )

        # Aplicamos la regla de actualización de Q-learning.
        q_nuevo = q_actual + self.alpha * (
            reward
            + self.gamma * mejor_q_futuro
            - q_actual
        )

        # Guardamos el nuevo valor en la tabla Q.
        self.Q[(state, action)] = float(q_nuevo)

        # Devolvemos cuánto ha cambiado Q.
        # Nos servirá para analizar la evolución del aprendizaje.
        return abs(q_nuevo - q_actual)

    # ------------------------------------------------------------------
    # ENTRENAMIENTO
    # ------------------------------------------------------------------

    def trainQLearning(self, episodes: int = 5000, eval_every: int = 100) -> List[str]:
        """
        Entrena el agente durante el número indicado de episodios.

        En cada episodio empezamos sin sondas y vamos seleccionando
        una a una hasta completar las k necesarias.

        Después de cada acción actualizamos la tabla Q.

        También guardamos distintas métricas para estudiar
        cómo evoluciona el entrenamiento.

        Cada eval_every episodios evaluamos la política actual,
        sin exploración, para comprobar si está mejorando.
        """

        if episodes <= 0:
            raise ValueError(
                "episodes debe ser un entero positivo."
            )

        # Reiniciamos la tabla Q y las métricas para comenzar
        # un entrenamiento nuevo desde cero.
        self.Q = {}
        self.epsilon = self.epsilon_initial

        self.episode_rewards = []
        self.q_deltas = []
        self.qtable_sizes = []
        self.epsilon_history = []
        self.policy_scores = []

        # Empezamos a medir el tiempo de entrenamiento.
        inicio = time.perf_counter()

        for episodio in range(episodes):

            # Cada episodio empieza sin ninguna sonda seleccionada.
            estado = self.getInitialState()

            recompensa_total = 0.0
            cambio_q_episodio = 0.0

            # Seguimos seleccionando sondas hasta llegar a k.
            while not self.isTerminalState(estado):

                # Elegimos una sonda utilizando epsilon-greedy.
                accion = self.chooseAction(
                    estado,
                    explore=True
                )

                # Calculamos la recompensa de añadir esa sonda.
                recompensa = self.getReward(estado, accion)

                # Construimos el estado con la nueva sonda.
                siguiente_estado = self.getNextState(
                    estado,
                    accion
                )

                # Actualizamos Q y acumulamos cuánto ha cambiado.
                cambio_q_episodio += self.updateQ(
                    estado,
                    accion,
                    recompensa,
                    siguiente_estado
                )

                # Sumamos la recompensa obtenida.
                recompensa_total += recompensa

                # Avanzamos al siguiente estado.
                estado = siguiente_estado

            # Guardamos los resultados de este episodio.
            self.episode_rewards.append(recompensa_total)
            self.q_deltas.append(cambio_q_episodio)
            self.qtable_sizes.append(len(self.Q))
            self.epsilon_history.append(self.epsilon)

            # Reducimos epsilon poco a poco.
            # Así el agente explora más al principio y aprovecha
            # progresivamente lo que ha aprendido.
            #
            # Nunca dejamos que baje de epsilon_min.
            self.epsilon = max(
                self.epsilon_min,
                self.epsilon * self.epsilon_decay
            )

            # Cada cierto número de episodios comprobamos
            # qué puntuación obtiene la política actual.
            if eval_every > 0 and (episodio + 1) % eval_every == 0:

                inicio_evaluacion = time.perf_counter()

                # Obtenemos la selección siguiendo los mejores
                # valores Q, sin realizar exploración.
                seleccion_actual = self.extractPolicy()

                puntuacion_actual = self.fo.puntuacio(
                    seleccion_actual
                )

                self.policy_scores.append(
                    (episodio + 1, puntuacion_actual)
                )

                # Descontamos el tiempo de esta evaluación
                # para medir solo el entrenamiento.
                tiempo_evaluacion = (
                    time.perf_counter() - inicio_evaluacion
                )

                inicio += tiempo_evaluacion

        # Guardamos el tiempo total de entrenamiento.
        self.training_time_ = time.perf_counter() - inicio

        # Una vez terminado, extraemos la selección final
        # utilizando la política aprendida.
        self.selected_indices_ = self.extractPolicy()

        return self.selected_indices_.copy()

    def seleccionar(self, episodes: int = 5000, eval_every: int = 100) -> Solucio:
        """
        Entrena Q-learning y devuelve la selección final.

        Utilizamos el formato Solucio para que los resultados
        sean compatibles con los de A* y las baselines del grupo.
        """

        # Entrenamos el agente y obtenemos las sondas elegidas.
        seleccion = self.trainQLearning(
            episodes=episodes,
            eval_every=eval_every
        )

        # Calculamos las métricas utilizando la función objetivo común.
        return Solucio(
            nom="Q-learning",
            sondes=seleccion,
            puntuacio=self.fo.puntuacio(seleccion),
            rellevancia_mitjana=self.fo.rellevancia_mitjana(seleccion),
            redundancia_mitjana=self.fo.redundancia_mitjana(seleccion),
            temps_s=self.training_time_,
            extra={
                "episodis": episodes,
                "mida_taula_q": len(self.Q),
                "llavor": self.seed,
            },
        )


    # ------------------------------------------------------------------
    # ANALISIS DE CONVERGENCIA Y EFICIENCIA
    # ------------------------------------------------------------------

    def getTrainingMetrics(self, window: int = 100) -> dict:
        """
        Devuelve un resumen del entrenamiento.

        Nos permite consultar el tiempo empleado, el tamaño
        de la tabla Q y cómo han evolucionado las recompensas
        y los valores Q en los últimos episodios.
        """

        # No podemos calcular las métricas si no hemos entrenado.
        if not self.episode_rewards:
            raise ValueError(
                "Primero debes ejecutar trainQLearning()."
            )

        if window <= 0:
            raise ValueError("window debe ser positivo.")

        # Si hemos entrenado menos episodios que los indicados
        # en window, utilizamos todos los disponibles.
        num_episodios = min(
            window,
            len(self.episode_rewards)
        )

        return {
            "episodes": len(self.episode_rewards),

            "training_time_seconds": self.training_time_,

            "seconds_per_episode": (
                self.training_time_ / len(self.episode_rewards)
            ),

            "qtable_size": len(self.Q),

            # Recompensa media de los últimos episodios.
            "mean_reward_last_window": float(
                np.mean(self.episode_rewards[-num_episodios:])
            ),

            # Cambio medio de Q en los últimos episodios.
            "mean_q_delta_last_window": float(
                np.mean(self.q_deltas[-num_episodios:])
            ),

            "final_epsilon": self.epsilon,
        }

    def plotTraining(
        self,
        window: int = 100,
        path: Optional[str] = None
    ) -> None:
        """
        Genera las gráficas para analizar el entrenamiento.

        Mostramos cuatro aspectos:
        1. La recompensa obtenida en cada episodio.
        2. Cuánto cambian los valores Q.
        3. Cómo disminuye epsilon.
        4. La puntuación de la política greedy.

        Si indicamos una ruta, guardamos la figura.
        En caso contrario, la mostramos por pantalla.
        """

        if not self.episode_rewards:
            raise ValueError(
                "Primero debes ejecutar trainQLearning()."
            )

        if window <= 0:
            raise ValueError("window debe ser positivo.")

        def moving_average(valores):
            """
            Calcula una media móvil para suavizar la gráfica.

            Así podemos ver mejor la tendencia general
            sin que destaquen tanto las variaciones entre episodios.
            """

            valores = np.asarray(valores, dtype=float)
            tamano_ventana = min(window, len(valores))

            return np.convolve(
                valores,
                np.ones(tamano_ventana) / tamano_ventana,
                mode="valid"
            )

        # Creamos una figura con cuatro gráficas.
        figura, graficas = plt.subplots(
            4, 1, figsize=(9, 13)
        )

        # ------------------------------------------------------
        # 1. RECOMPENSA POR EPISODIO
        # ------------------------------------------------------

        # Mostramos las recompensas individuales con transparencia.
        graficas[0].plot(
            self.episode_rewards,
            alpha=0.25,
            label="Recompensa por episodio"
        )

        # Añadimos la media móvil para ver mejor la evolución.
        recompensa_media = moving_average(
            self.episode_rewards
        )

        tamano_ventana = min(
            window,
            len(self.episode_rewards)
        )

        graficas[0].plot(
            np.arange(len(recompensa_media)) + tamano_ventana - 1,
            recompensa_media,
            label=f"Media móvil ({tamano_ventana})"
        )

        graficas[0].set_title(
            "Recompensa durante el entrenamiento"
        )
        graficas[0].set_xlabel("Episodio")
        graficas[0].set_ylabel("Recompensa")
        graficas[0].legend()

        # ------------------------------------------------------
        # 2. CAMBIOS EN LA TABLA Q
        # ------------------------------------------------------

        # Representamos cuánto se han modificado los valores Q
        # durante cada episodio.
        graficas[1].plot(self.q_deltas)

        graficas[1].set_title(
            "Cambio acumulado de los valores Q por episodio"
        )
        graficas[1].set_xlabel("Episodio")
        graficas[1].set_ylabel(
            "Suma de cambios |Q nuevo - Q anterior|"
        )

        # ------------------------------------------------------
        # 3. EVOLUCIÓN DE EPSILON
        # ------------------------------------------------------

        # Esta gráfica permite comprobar cómo vamos reduciendo
        # la probabilidad de elegir acciones aleatorias.
        graficas[2].plot(self.epsilon_history)

        graficas[2].set_title("Evolución de epsilon")
        graficas[2].set_xlabel("Episodio")
        graficas[2].set_ylabel("Epsilon")

        # ------------------------------------------------------
        # 4. PUNTUACIÓN DE LA POLÍTICA GREEDY
        # ------------------------------------------------------

        # Mostramos las puntuaciones obtenidas cuando evaluamos
        # la política sin exploración durante el entrenamiento.
        if self.policy_scores:

            episodios_evaluados, puntuaciones = zip(
                *self.policy_scores
            )

            graficas[3].plot(
                episodios_evaluados,
                puntuaciones,
                marker="o",
                markersize=3
            )
        graficas[3].set_title(
            "Puntuación de la política greedy (a maximizar)"
        )
        graficas[3].set_xlabel("Episodio")
        graficas[3].set_ylabel("puntuacio(S)")

        # Ajustamos los espacios para que no se solapen
        # los títulos y las etiquetas.
        plt.tight_layout()

        if path is not None:
            # Guardamos la figura si se ha indicado una ruta.
            figura.savefig(path, dpi=150)
            plt.close(figura)

        else:
            # Si no hay ruta, mostramos las gráficas.
            plt.show()

    # ------------------------------------------------------------------
    # SELECCIÓN FINAL Y EVALUACIÓN
    # ------------------------------------------------------------------

    def extractPolicy(self) -> List[str]:
        """
        Obtiene las k sondas siguiendo la política aprendida.

        En esta fase ya no exploramos: elegimos siempre
        una de las acciones con mayor valor Q.

        La tabla Q no se modifica durante este proceso.
        """

        # Empezamos con una selección vacía.
        estado = self.getInitialState()
        seleccionadas = []

        # Añadimos sondas hasta completar las k necesarias.
        while not self.isTerminalState(estado):
            # Elegimos la mejor acción conocida, sin exploración.
            accion = self.chooseAction(
                estado,
                explore=False
            )

            # Guardamos la sonda elegida.
            seleccionadas.append(accion)

            # Actualizamos el estado con esa sonda.
            estado = self.getNextState(
                estado,
                accion
            )

        return seleccionadas

    def evaluateSelection(
        self,
        selected_indices: Sequence[str]
    ) -> dict:
        """
        Evalúa un conjunto de sondas ya seleccionado.

        Calculamos:
        - La relevancia media.
        - La redundancia media.
        - La puntuación total de la selección.

        Utilizamos las funciones del grupo para que los resultados
        sean comparables con los de A* y las baselines.
        """

        seleccion = list(selected_indices)

        # Comprobamos que haya exactamente k sondas.
        if len(seleccion) != self.k:
            raise ValueError(
                f"La selección debe contener exactamente {self.k} sondas."
            )

        # No permitimos que una misma sonda aparezca dos veces.
        if len(set(seleccion)) != len(seleccion):
            raise ValueError(
                "La selección contiene índices repetidos."
            )

        # Todas las sondas deben pertenecer al conjunto
        # de candidatas que estamos utilizando.
        if any(sonda not in self.sondas for sonda in seleccion):
            raise ValueError(
                "La selección contiene sondas que no son candidatas."
            )

        # Calculamos las métricas con la función objetivo común.
        return {
            "selected_indices": seleccion,

            "mean_relevance": self.fo.rellevancia_mitjana(
                seleccion
            ),

            "mean_redundancy": self.fo.redundancia_mitjana(
                seleccion
            ),

            "objective_score": self.fo.puntuacio(
                seleccion
            ),
        }
