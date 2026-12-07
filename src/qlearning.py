"""
Q-learning tabular para selección de sondas de expresión génica (objetivo 5).

Cada estado es el conjunto (frozenset) de sondas ya seleccionadas.
Cada acción consiste en añadir una sonda que todavía no esté seleccionada.
El episodio termina cuando se han seleccionado k sondas.

La recompensa NO se define aquí: se obtiene de la función objetivo común
del grupo (FuncioObjectiu.recompensa_accio = -cost_accio), de modo que
A*, Q-learning y las líneas base optimizan exactamente el mismo criterio.
Para |S| = k, la suma de recompensas de un episodio es puntuacio(S) - 1.
"""
from __future__ import annotations

import random
import time
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from .baselines import Solucio
from .objective import FuncioObjectiu


State = FrozenSet[str]
QKey = Tuple[State, str]


class QLearning:
    """
    Implementa Q-learning tabular para seleccionar un subconjunto de sondas.

    Parameters
    ----------
    fo : FuncioObjectiu
        Función objetivo común (aporta candidatas, relevancia, correlación,
        k, lambda y la recompensa). Es la misma que usan A* y las baselines.
    alpha : float, default=1.0
        Tasa de aprendizaje. El entorno es determinista (misma acción en el
        mismo estado => misma recompensa), por lo que alpha=1 es válido y evita
        que, con Q inicial 0, el agente prefiera acciones poco visitadas en
        lugar de las mejores (con alpha=0.1 ocurría).
    gamma : float, default=0.95
        Factor de descuento.
    epsilon : float, default=1.0
        Probabilidad inicial de exploración.
    epsilon_min : float, default=0.01
        Valor mínimo de epsilon.
    epsilon_decay : float, default=0.995
        Factor multiplicativo para reducir epsilon al final de cada episodio.
    seed : int or None
        Semilla para reproducibilidad.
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
        if not 0 < alpha <= 1:
            raise ValueError("alpha debe estar en el intervalo (0, 1].")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma debe estar en el intervalo [0, 1].")
        if not 0 <= epsilon <= 1 or not 0 <= epsilon_min <= 1:
            raise ValueError("epsilon y epsilon_min deben estar entre 0 y 1.")
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay debe estar en el intervalo (0, 1].")

        self.fo = fo
        # Las sondas son los identificadores (str) de ConjuntCandidates.
        self.sondas: List[str] = list(fo.cand.sondes)
        self.n_sondas = len(self.sondas)
        self.k = fo.k

        # Copias en NumPy de los datos de fo, solo para acelerar el cálculo
        # (la fórmula es la misma que fo.cost_accio; ver tests).
        self._idx = {s: i for i, s in enumerate(self.sondas)}
        self._r = fo.cand.rellevancia.loc[self.sondas].to_numpy(dtype=float)
        self._rho = fo.cand.corr_abs.loc[self.sondas, self.sondas].to_numpy(dtype=float)

        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_initial = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.seed = seed

        self.Q: Dict[QKey, float] = {}

        # Métricas guardadas durante el entrenamiento.
        self.episode_rewards: List[float] = []
        self.q_deltas: List[float] = []
        self.qtable_sizes: List[int] = []
        self.epsilon_history: List[float] = []
        # (episodio, puntuación de la política greedy), para ver convergencia.
        self.policy_scores: List[Tuple[int, float]] = []

        self.selected_indices_: Optional[List[str]] = None
        self.training_time_: Optional[float] = None

        self.rng = random.Random(seed)

    # ------------------------------------------------------------------
    # ESTADOS Y ACCIONES
    # ------------------------------------------------------------------

    def getInitialState(self) -> State:
        """Devuelve el estado inicial: ninguna sonda seleccionada."""
        return frozenset()

    def isTerminalState(self, state: State) -> bool:
        """Comprueba si ya se han seleccionado k sondas."""
        return self.fo.es_terminal(state)

    def getPossibleActions(self, state: State) -> List[str]:
        """
        Devuelve las sondas que todavía no se han seleccionado.
        Cada acción es el identificador de una sonda candidata.
        """
        return [s for s in self.sondas if s not in state]

    def getNextState(self, state: State, action: str) -> State:
        """Construye el estado siguiente añadiendo la sonda elegida."""
        if action in state or action not in self._idx:
            raise ValueError("La acción no es válida para el estado actual.")
        return state.union({action})

    # ------------------------------------------------------------------
    # RECOMPENSA Y TABLA Q
    # ------------------------------------------------------------------

    def _rewards(self, state: State) -> np.ndarray:
        """Recompensa de añadir cada sonda a `state` (vector sobre self.sondas).

        Equivale a fo.recompensa_accio(state, i) = -fo.cost_accio(state, i).
        """
        sel = [self._idx[s] for s in state]
        redundancy = self._rho[:, sel].sum(axis=1) if sel else 0.0
        cost = (1.0 - self._r) * self.fo._w_rel + self.fo.lam * self.fo._w_red * redundancy
        return -cost

    def getReward(self, state: State, action: str) -> float:
        """
        Recompensa por añadir una sonda.

        Es la de la función objetivo común del grupo
        (recompensa_accio = -cost_accio): premia la relevancia de la nueva
        sonda y penaliza su correlación con las ya presentes en el estado.
        """
        return float(self._rewards(state)[self._idx[action]])

    def getQValue(self, state: State, action: str) -> float:
        """Devuelve Q(estado, acción), o 0 si todavía no se ha visitado."""
        return self.Q.get((state, action), 0.0)

    def _qValues(self, state: State, actions: List[str]) -> List[float]:
        """Q de todas las acciones dadas (0 si el par no se ha visitado)."""
        return [self.Q.get((state, a), 0.0) for a in actions]

    def chooseAction(self, state: State, explore: bool = True) -> str:
        """
        Selecciona una acción usando epsilon-greedy.

        Si explore=True, se permite exploración según epsilon.
        Si explore=False, se elige siempre una acción con Q máximo.
        En caso de empate, se desempata aleatoriamente.
        """
        actions = self.getPossibleActions(state)
        if not actions:
            raise ValueError("No hay acciones disponibles: el estado es terminal.")

        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(actions)

        q_values = np.asarray(self._qValues(state, actions))
        best_q = q_values.max()
        # np.isclose sobre el vector entero (mucho más rápido que uno a uno).
        best_actions = [
            action for action, is_best in zip(actions, np.isclose(q_values, best_q))
            if is_best
        ]
        return self.rng.choice(best_actions)

    def updateQ(
        self,
        state: State,
        action: str,
        reward: float,
        next_state: State,
    ) -> float:
        """
        Actualiza Q con la regla de Q-learning.

        En un estado terminal no se añade valor futuro:
        Q <- Q + alpha * (reward - Q).
        """
        current_q = self.getQValue(state, action)

        if self.isTerminalState(next_state):
            best_future_q = 0.0
        else:
            next_actions = self.getPossibleActions(next_state)
            best_future_q = max(
                self._qValues(next_state, next_actions), default=0.0
            )

        new_q = current_q + self.alpha * (
            reward + self.gamma * best_future_q - current_q
        )
        self.Q[(state, action)] = float(new_q)
        return abs(new_q - current_q)

    # ------------------------------------------------------------------
    # ENTRENAMIENTO
    # ------------------------------------------------------------------

    def trainQLearning(self, episodes: int = 5000, eval_every: int = 100) -> List[str]:
        """
        Entrena el agente durante el número indicado de episodios.

        Devuelve las k sondas de la política greedy final.
        Cada episodio construye una selección completa de k sondas.
        Si eval_every > 0, cada eval_every episodios se guarda la puntuación
        de la política greedy actual (para estudiar la convergencia).
        """
        if episodes <= 0:
            raise ValueError("episodes debe ser un entero positivo.")

        self.Q = {}
        self.epsilon = self.epsilon_initial
        self.episode_rewards = []
        self.q_deltas = []
        self.qtable_sizes = []
        self.epsilon_history = []
        self.policy_scores = []

        start_time = time.perf_counter()

        for episode in range(episodes):
            state = self.getInitialState()
            total_reward = 0.0
            episode_delta = 0.0

            while not self.isTerminalState(state):
                action = self.chooseAction(state, explore=True)
                reward = self.getReward(state, action)
                next_state = self.getNextState(state, action)

                episode_delta += self.updateQ(
                    state, action, reward, next_state
                )

                total_reward += reward
                state = next_state

            self.episode_rewards.append(total_reward)
            self.q_deltas.append(episode_delta)
            self.qtable_sizes.append(len(self.Q))
            self.epsilon_history.append(self.epsilon)

            # Reducimos la exploración gradualmente.
            self.epsilon = max(
                self.epsilon_min,
                self.epsilon * self.epsilon_decay,
            )

            # Puntuación de la política greedy (fuera del tiempo de entrenamiento).
            if eval_every > 0 and (episode + 1) % eval_every == 0:
                t_eval = time.perf_counter()
                self.policy_scores.append(
                    (episode + 1, self.fo.puntuacio(self.extractPolicy()))
                )
                start_time += time.perf_counter() - t_eval

        self.training_time_ = time.perf_counter() - start_time
        self.selected_indices_ = self.extractPolicy()
        return self.selected_indices_.copy()

    def seleccionar(self, episodes: int = 5000, eval_every: int = 100) -> Solucio:
        """
        Entrena y devuelve el resultado como Solucio (mismo formato que las
        baselines y A*), listo para el Avaluador/Informe del grupo.
        """
        S = self.trainQLearning(episodes=episodes, eval_every=eval_every)
        return Solucio(
            nom="Q-learning",
            sondes=S,
            puntuacio=self.fo.puntuacio(S),
            rellevancia_mitjana=self.fo.rellevancia_mitjana(S),
            redundancia_mitjana=self.fo.redundancia_mitjana(S),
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
        """Resume convergencia aproximada y eficiencia del entrenamiento."""
        if not self.episode_rewards:
            raise ValueError("Primero debes ejecutar trainQLearning().")
        if window <= 0:
            raise ValueError("window debe ser positivo.")

        n = min(window, len(self.episode_rewards))
        return {
            "episodes": len(self.episode_rewards),
            "training_time_seconds": self.training_time_,
            "seconds_per_episode": self.training_time_ / len(self.episode_rewards),
            "qtable_size": len(self.Q),
            "mean_reward_last_window": float(np.mean(self.episode_rewards[-n:])),
            "mean_q_delta_last_window": float(np.mean(self.q_deltas[-n:])),
            "final_epsilon": self.epsilon,
        }

    def plotTraining(self, window: int = 100, path: Optional[str] = None) -> None:
        """Dibuja recompensa, cambio de Q, epsilon y puntuación greedy.

        Si se indica `path`, guarda la figura en ese archivo en lugar de mostrarla.
        """
        if not self.episode_rewards:
            raise ValueError("Primero debes ejecutar trainQLearning().")
        if window <= 0:
            raise ValueError("window debe ser positivo.")

        import matplotlib.pyplot as plt

        def moving_average(values):
            values = np.asarray(values, dtype=float)
            n = min(window, len(values))
            return np.convolve(values, np.ones(n) / n, mode="valid")

        fig, axes = plt.subplots(4, 1, figsize=(9, 13))

        axes[0].plot(self.episode_rewards, alpha=0.25, label="Recompensa por episodio")
        axes[0].plot(
            np.arange(len(moving_average(self.episode_rewards))) + min(window, len(self.episode_rewards)) - 1,
            moving_average(self.episode_rewards),
            label=f"Media móvil ({min(window, len(self.episode_rewards))})",
        )
        axes[0].set_title("Recompensa durante el entrenamiento")
        axes[0].set_xlabel("Episodio")
        axes[0].set_ylabel("Recompensa")
        axes[0].legend()

        axes[1].plot(self.q_deltas)
        axes[1].set_title("Cambio acumulado de los valores Q por episodio")
        axes[1].set_xlabel("Episodio")
        axes[1].set_ylabel("Suma de cambios |Q nuevo - Q anterior|")

        axes[2].plot(self.epsilon_history)
        axes[2].set_title("Evolución de epsilon")
        axes[2].set_xlabel("Episodio")
        axes[2].set_ylabel("Epsilon")

        if self.policy_scores:
            eps, scores = zip(*self.policy_scores)
            axes[3].plot(eps, scores, marker="o", markersize=3)
        axes[3].set_title("Puntuación de la política greedy (a maximizar)")
        axes[3].set_xlabel("Episodio")
        axes[3].set_ylabel("puntuacio(S)")

        plt.tight_layout()
        if path is not None:
            fig.savefig(path, dpi=150)
            plt.close(fig)
        else:
            plt.show()

    # ------------------------------------------------------------------
    # POLÍTICA FINAL Y EVALUACIÓN
    # ------------------------------------------------------------------

    def extractPolicy(self) -> List[str]:
        """
        Extrae una selección de k sondas siguiendo la política greedy.

        No modifica la tabla Q ni utiliza exploración.
        """
        state = self.getInitialState()
        selected = []

        while not self.isTerminalState(state):
            action = self.chooseAction(state, explore=False)
            selected.append(action)
            state = self.getNextState(state, action)

        return selected

    def evaluateSelection(self, selected_indices: Sequence[str]) -> dict:
        """
        Calcula métricas de una selección:
        relevancia media, correlación absoluta media y puntuación total.

        Se usan las métricas de FuncioObjectiu para que coincidan con las
        de A* y las baselines.
        """
        selected = list(selected_indices)

        if len(selected) != self.k:
            raise ValueError(f"La selección debe contener exactamente {self.k} sondas.")
        if len(set(selected)) != len(selected):
            raise ValueError("La selección contiene índices repetidos.")
        if any(s not in self.sondas for s in selected):
            raise ValueError("La selección contiene sondas que no son candidatas.")

        return {
            "selected_indices": selected,
            "mean_relevance": self.fo.rellevancia_mitjana(selected),
            "mean_redundancy": self.fo.redundancia_mitjana(selected),
            "objective_score": self.fo.puntuacio(selected),
        }